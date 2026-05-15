import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression
import sympy as sp

class UnderwaterTargetLocalization:
    """水下目标定位与反演类"""
    
    def __init__(self, sound_speed=1500.0):
        """
        初始化
        
        参数:
        sound_speed: 声速 (m/s)
        """
        self.v = sound_speed
        self.results = {}
        
    def load_data_from_text(self, data_text):
        """
        从文本数据加载测量数据
        
        参数:
        data_text: 包含数据的字符串
        
        返回:
        pandas DataFrame
        """
        # 解析文本数据
        lines = data_text.strip().split('\n')
        data = []
        for line in lines[1:]:  # 跳过表头
            if line.strip():
                parts = line.split()
                if len(parts) >= 3:
                    data.append({
                        'ship_x': float(parts[0]),
                        'time_A': float(parts[1]),
                        'time_B': float(parts[2])
                    })
        
        return pd.DataFrame(data)
    
    def time_to_distance(self, time_ms, round_trip=True):
        """
        将回波时间转换为距离
        
        参数:
        time_ms: 回波时间 (毫秒)
        round_trip: 是否为往返时间 (默认为True)
        
        返回:
        距离 (米)
        """
        time_s = time_ms / 1000.0
        if round_trip:
            return self.v * time_s / 2.0
        else:
            return self.v * time_s
    
    def solve_problem1_least_squares(self, data, assume_y_zero=True):
        """
        使用最小二乘法求解问题1
        
        参数:
        data: 包含测量数据的DataFrame
        assume_y_zero: 是否假设y=0
        
        返回:
        求解结果字典
        """
        # 提取数据
        x_ship = data['ship_x'].values.reshape(-1, 1)
        t_A = data['time_A'].values
        t_B = data['time_B'].values
        
        # 计算单程距离
        d_A = self.time_to_distance(t_A)
        d_B = self.time_to_distance(t_B)
        
        if assume_y_zero:
            # 假设y_A = y_B = 0的情况
            # 使用最小二乘法直接求解x_A, x_B, H
            
            # 构建线性方程组: (x_i - x_A)^2 + H^2 = d_Ai^2
            # 展开: x_i^2 - 2*x_i*x_A + (x_A^2 + H^2) = d_Ai^2
            # 令 R_A^2 = x_A^2 + H^2
            
            # 对结核A
            A_A = np.column_stack([-2*x_ship, np.ones_like(x_ship)])
            b_A = d_A**2 - x_ship.flatten()**2
            
            # 求解线性方程组
            x_A, R_A2 = np.linalg.lstsq(A_A, b_A, rcond=None)[0]
            
            # 计算H
            H_A = np.sqrt(max(0, R_A2 - x_A**2))
            
            # 对结核B
            A_B = np.column_stack([-2*x_ship, np.ones_like(x_ship)])
            b_B = d_B**2 - x_ship.flatten()**2
            
            x_B, R_B2 = np.linalg.lstsq(A_B, b_B, rcond=None)[0]
            H_B = np.sqrt(max(0, R_B2 - x_B**2))
            
            # 取平均深度
            H = (H_A + H_B) / 2
            
            return {
                'x_A': x_A,
                'y_A': 0.0,
                'x_B': x_B,
                'y_B': 0.0,
                'H_A': H_A,
                'H_B': H_B,
                'H': H,
                'method': 'Linear LS with y=0 assumption'
            }
        
        else:
            # 不假设y=0的情况，使用非线性最小二乘
            # 需要同时求解x_A, y_A, x_B, y_B, H
            
            def residuals(params, x_ship, d_A, d_B):
                """计算残差"""
                x_A, y_A, x_B, y_B, H = params
                
                # 计算理论距离
                d_A_pred = np.sqrt((x_ship - x_A)**2 + y_A**2 + H**2)
                d_B_pred = np.sqrt((x_ship - x_B)**2 + y_B**2 + H**2)
                
                # 残差
                res_A = d_A - d_A_pred
                res_B = d_B - d_B_pred
                
                return np.concatenate([res_A, res_B])
            
            # 初始猜测
            x0 = [0, 0, 0, 0, 70]
            
            # 求解非线性最小二乘
            result = least_squares(
                residuals, 
                x0, 
                args=(x_ship.flatten(), d_A, d_B),
                bounds=([-200, -200, -200, -200, 0], 
                       [200, 200, 200, 200, 200])
            )
            
            x_A, y_A, x_B, y_B, H = result.x
            
            return {
                'x_A': x_A,
                'y_A': y_A,
                'x_B': x_B,
                'y_B': y_B,
                'H': H,
                'method': 'Nonlinear LS',
                'success': result.success
            }
    
    def solve_problem1_geometric(self, data):
        """
        使用几何方法求解问题1
        基于双曲线定位原理
        """
        x_ship = data['ship_x'].values
        t_A = data['time_A'].values
        t_B = data['time_B'].values
        
        d_A = self.time_to_distance(t_A)
        d_B = self.time_to_distance(t_B)
        
        # 使用对称性，假设目标在船轨迹下方
        # 通过时间差计算目标位置
        
        # 方法1: 利用最小回波时间点
        min_idx_A = np.argmin(t_A)
        min_idx_B = np.argmin(t_B)
        
        # 初步估计x坐标
        x_A_est = x_ship[min_idx_A]
        x_B_est = x_ship[min_idx_B]
        
        # 通过曲线拟合优化
        def fit_parabola(x, t):
            """拟合抛物线找到最小值点"""
            coeffs = np.polyfit(x, t, 2)
            # 抛物线顶点x坐标 = -b/(2a)
            return -coeffs[1] / (2 * coeffs[0])
        
        x_A_opt = fit_parabola(x_ship, t_A)
        x_B_opt = fit_parabola(x_ship, t_B)
        
        # 计算深度H
        # 在最小时间点，距离d_min = sqrt(y^2 + H^2)
        # 但y未知，假设y=0
        d_min_A = self.time_to_distance(t_A[min_idx_A])
        d_min_B = self.time_to_distance(t_B[min_idx_B])
        
        H_A = np.sqrt(d_min_A**2 - (x_ship[min_idx_A] - x_A_opt)**2)
        H_B = np.sqrt(d_min_B**2 - (x_ship[min_idx_B] - x_B_opt)**2)
        
        H = (H_A + H_B) / 2
        
        return {
            'x_A': x_A_opt,
            'y_A': 0.0,
            'x_B': x_B_opt,
            'y_B': 0.0,
            'H': H,
            'method': 'Parabolic fitting'
        }
    
    def solve_problem1_analytical(self, data):
        """
        使用解析法求解问题1
        基于双曲线方程解析解
        """
        x_ship = data['ship_x'].values
        t = data[['time_A', 'time_B']].values
        
        n_points = len(x_ship)
        n_targets = 2
        
        # 构建矩阵方程
        A = []
        b = []
        
        for i in range(n_points):
            for k in range(n_targets):
                d = self.time_to_distance(t[i, k])
                # 方程: (x_ship[i] - x_k)^2 + y_k^2 + H^2 = d^2
                # 线性化: -2*x_ship[i]*x_k + (x_k^2 + y_k^2 + H^2) = d^2 - x_ship[i]^2
                row = np.zeros(1 + 2 * n_targets)  # 1 for R^2, 2 for each x_k
                
                # x_k的系数
                row[k] = -2 * x_ship[i]
                # R^2的系数 (R_k^2 = x_k^2 + y_k^2 + H^2)
                row[-1] = 1
                
                A.append(row)
                b.append(d**2 - x_ship[i]**2)
        
        A = np.array(A)
        b = np.array(b)
        
        # 求解线性方程组
        try:
            params = np.linalg.lstsq(A, b, rcond=None)[0]
            
            x_A, x_B, R2 = params[0], params[1], params[-1]
            
            # 假设y_A = y_B = 0，计算H
            H = np.sqrt(R2 - (x_A**2 + x_B**2)/2)
            
            return {
                'x_A': x_A,
                'y_A': 0.0,
                'x_B': x_B,
                'y_B': 0.0,
                'H': H,
                'method': 'Analytical solution'
            }
        except:
            return None
    
    def calculate_error(self, data, solution):
        """
        计算定位误差
        
        参数:
        data: 测量数据
        solution: 求解结果
        
        返回:
        误差统计
        """
        x_ship = data['ship_x'].values
        t_A_meas = data['time_A'].values
        t_B_meas = data['time_B'].values
        
        # 提取解
        x_A = solution.get('x_A', 0)
        y_A = solution.get('y_A', 0)
        x_B = solution.get('x_B', 0)
        y_B = solution.get('y_B', 0)
        H = solution.get('H', 0)
        
        # 计算理论回波时间
        d_A_pred = np.sqrt((x_ship - x_A)**2 + y_A**2 + H**2)
        d_B_pred = np.sqrt((x_ship - x_B)**2 + y_B**2 + H**2)
        
        t_A_pred = 2 * d_A_pred / self.v * 1000  # 转换为毫秒
        t_B_pred = 2 * d_B_pred / self.v * 1000
        
        # 计算误差
        error_A = t_A_meas - t_A_pred
        error_B = t_B_meas - t_B_pred
        
        return {
            'RMSE_A': np.sqrt(np.mean(error_A**2)),
            'RMSE_B': np.sqrt(np.mean(error_B**2)),
            'MAE_A': np.mean(np.abs(error_A)),
            'MAE_B': np.mean(np.abs(error_B)),
            'MaxError_A': np.max(np.abs(error_A)),
            'MaxError_B': np.max(np.abs(error_B)),
            'predictions_A': t_A_pred,
            'predictions_B': t_B_pred
        }
    
    def visualize_solution(self, data, solution, errors=None):
        """
        可视化求解结果
        
        参数:
        data: 测量数据
        solution: 求解结果
        errors: 误差统计
        """
        fig = plt.figure(figsize=(15, 10))
        
        # 1. 船轨迹与目标位置
        ax1 = plt.subplot(2, 2, 1)
        x_ship = data['ship_x'].values
        
        # 绘制船的位置
        ax1.scatter(x_ship, np.zeros_like(x_ship), c='blue', label='测量船位置', s=100)
        
        # 绘制目标位置
        ax1.scatter(solution['x_A'], solution['y_A'], c='red', s=200, marker='*', label=f"结核A ({solution['x_A']:.2f}, {solution['y_A']:.2f})")
        ax1.scatter(solution['x_B'], solution['y_B'], c='green', s=200, marker='*', label=f"结核B ({solution['x_B']:.2f}, {solution['y_B']:.2f})")
        
        # 绘制海底
        ax1.axhline(y=-solution.get('H', 0), color='brown', linestyle='--', label=f"海底 (深度={solution.get('H', 0):.2f}m)")
        
        ax1.set_xlabel('X 坐标 (m)')
        ax1.set_ylabel('Y 坐标 (m)')
        ax1.set_title('目标位置与船轨迹')
        ax1.legend()
        ax1.grid(True)
        ax1.axis('equal')
        
        # 2. 回波时间曲线
        ax2 = plt.subplot(2, 2, 2)
        
        t_A = data['time_A'].values
        t_B = data['time_B'].values
        
        # 绘制测量值
        ax2.scatter(x_ship, t_A, c='red', label='结核A测量值', s=50)
        ax2.scatter(x_ship, t_B, c='green', label='结核B测量值', s=50)
        
        # 绘制理论值（如果有）
        if errors and 'predictions_A' in errors:
            ax2.plot(x_ship, errors['predictions_A'], 'r--', label='结核A理论值', linewidth=2)
            ax2.plot(x_ship, errors['predictions_B'], 'g--', label='结核B理论值', linewidth=2)
        
        ax2.set_xlabel('船位 X 坐标 (m)')
        ax2.set_ylabel('回波时间 (ms)')
        ax2.set_title('回波时间曲线')
        ax2.legend()
        ax2.grid(True)
        
        # 3. 误差分析
        ax3 = plt.subplot(2, 2, 3)
        
        if errors:
            error_A = t_A - errors.get('predictions_A', np.zeros_like(t_A))
            error_B = t_B - errors.get('predictions_B', np.zeros_like(t_B))
            
            ax3.bar(x_ship - 2, error_A, width=4, label='结核A误差', alpha=0.7)
            ax3.bar(x_ship + 2, error_B, width=4, label='结核B误差', alpha=0.7)
            
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax3.set_xlabel('船位 X 坐标 (m)')
            ax3.set_ylabel('时间误差 (ms)')
            ax3.set_title('定位误差分析')
            ax3.legend()
            ax3.grid(True)
        
        # 4. 3D视图
        ax4 = plt.subplot(2, 2, 4, projection='3d')
        
        # 绘制船轨迹
        ax4.scatter(x_ship, np.zeros_like(x_ship), np.zeros_like(x_ship), 
                   c='blue', label='船轨迹', s=50)
        
        # 绘制目标
        ax4.scatter([solution['x_A']], [solution['y_A']], [-solution.get('H', 0)], 
                   c='red', s=200, marker='*', label='结核A')
        ax4.scatter([solution['x_B']], [solution['y_B']], [-solution.get('H', 0)], 
                   c='green', s=200, marker='*', label='结核B')
        
        # 绘制海底平面
        xx, yy = np.meshgrid(np.linspace(-150, 150, 10), np.linspace(-50, 50, 10))
        zz = np.ones_like(xx) * -solution.get('H', 0)
        ax4.plot_surface(xx, yy, zz, alpha=0.3, color='brown')
        
        ax4.set_xlabel('X (m)')
        ax4.set_ylabel('Y (m)')
        ax4.set_zlabel('Z (m)')
        ax4.set_title('3D空间视图')
        ax4.legend()
        
        plt.suptitle(f"水下目标定位结果 - 方法: {solution.get('method', 'Unknown')}", fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def run_analysis(self, data_text, method='all'):
        """
        运行完整分析
        
        参数:
        data_text: 数据文本
        method: 求解方法 ('linear', 'nonlinear', 'geometric', 'analytical', 'all')
        
        返回:
        分析结果
        """
        # 加载数据
        data = self.load_data_from_text(data_text)
        print("=== 数据加载完成 ===")
        print(data)
        print()
        
        results = {}
        
        # 使用不同方法求解
        if method in ['linear', 'all']:
            print("=== 使用线性最小二乘法求解 (假设y=0) ===")
            solution_linear = self.solve_problem1_least_squares(data, assume_y_zero=True)
            errors_linear = self.calculate_error(data, solution_linear)
            results['linear'] = {
                'solution': solution_linear,
                'errors': errors_linear
            }
            print(f"结核A坐标: ({solution_linear['x_A']:.4f}, {solution_linear['y_A']:.4f}, -{solution_linear['H']:.4f}) m")
            print(f"结核B坐标: ({solution_linear['x_B']:.4f}, {solution_linear['y_B']:.4f}, -{solution_linear['H']:.4f}) m")
            print(f"海底深度: {solution_linear['H']:.4f} m")
            print(f"RMSE_A: {errors_linear['RMSE_A']:.6f} ms, RMSE_B: {errors_linear['RMSE_B']:.6f} ms")
            print()
        
        if method in ['nonlinear', 'all']:
            print("=== 使用非线性最小二乘法求解 ===")
            solution_nonlinear = self.solve_problem1_least_squares(data, assume_y_zero=False)
            if solution_nonlinear.get('success', False):
                errors_nonlinear = self.calculate_error(data, solution_nonlinear)
                results['nonlinear'] = {
                    'solution': solution_nonlinear,
                    'errors': errors_nonlinear
                }
                print(f"结核A坐标: ({solution_nonlinear['x_A']:.4f}, {solution_nonlinear['y_A']:.4f}, -{solution_nonlinear['H']:.4f}) m")
                print(f"结核B坐标: ({solution_nonlinear['x_B']:.4f}, {solution_nonlinear['y_B']:.4f}, -{solution_nonlinear['H']:.4f}) m")
                print(f"海底深度: {solution_nonlinear['H']:.4f} m")
                print(f"RMSE_A: {errors_nonlinear['RMSE_A']:.6f} ms, RMSE_B: {errors_nonlinear['RMSE_B']:.6f} ms")
            else:
                print("非线性求解失败")
            print()
        
        if method in ['geometric', 'all']:
            print("=== 使用几何方法求解 ===")
            solution_geo = self.solve_problem1_geometric(data)
            errors_geo = self.calculate_error(data, solution_geo)
            results['geometric'] = {
                'solution': solution_geo,
                'errors': errors_geo
            }
            print(f"结核A坐标: ({solution_geo['x_A']:.4f}, {solution_geo['y_A']:.4f}, -{solution_geo['H']:.4f}) m")
            print(f"结核B坐标: ({solution_geo['x_B']:.4f}, {solution_geo['y_B']:.4f}, -{solution_geo['H']:.4f}) m")
            print(f"海底深度: {solution_geo['H']:.4f} m")
            print(f"RMSE_A: {errors_geo['RMSE_A']:.6f} ms, RMSE_B: {errors_geo['RMSE_B']:.6f} ms")
            print()
        
        if method in ['analytical', 'all']:
            print("=== 使用解析法求解 ===")
            solution_analytical = self.solve_problem1_analytical(data)
            if solution_analytical:
                errors_analytical = self.calculate_error(data, solution_analytical)
                results['analytical'] = {
                    'solution': solution_analytical,
                    'errors': errors_analytical
                }
                print(f"结核A坐标: ({solution_analytical['x_A']:.4f}, {solution_analytical['y_A']:.4f}, -{solution_analytical['H']:.4f}) m")
                print(f"结核B坐标: ({solution_analytical['x_B']:.4f}, {solution_analytical['y_B']:.4f}, -{solution_analytical['H']:.4f}) m")
                print(f"海底深度: {solution_analytical['H']:.4f} m")
                print(f"RMSE_A: {errors_analytical['RMSE_A']:.6f} ms, RMSE_B: {errors_analytical['RMSE_B']:.6f} ms")
            else:
                print("解析法求解失败")
            print()
        
        # 比较不同方法
        if len(results) > 1:
            print("=== 方法比较 ===")
            comparison_data = []
            for method_name, result in results.items():
                sol = result['solution']
                err = result['errors']
                comparison_data.append({
                    '方法': method_name,
                    'x_A': f"{sol['x_A']:.4f}",
                    'y_A': f"{sol['y_A']:.4f}",
                    'x_B': f"{sol['x_B']:.4f}",
                    'y_B': f"{sol['y_B']:.4f}",
                    'H': f"{sol.get('H', 0):.4f}",
                    'RMSE_A': f"{err['RMSE_A']:.6f}",
                    'RMSE_B': f"{err['RMSE_B']:.6f}"
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            print(comparison_df.to_string(index=False))
            print()
        
        # 可视化最佳结果
        if results:
            # 选择RMSE最小的结果
            best_method = min(results.keys(), 
                            key=lambda m: results[m]['errors']['RMSE_A'] + results[m]['errors']['RMSE_B'])
            best_result = results[best_method]
            
            print(f"=== 最佳方法: {best_method} ===")
            self.visualize_solution(data, best_result['solution'], best_result['errors'])
        
        return results


# 主程序
if __name__ == "__main__":
    # 问题1的数据
    data_text = """船位置x(m)	结核A回波时间(ms)	结核B回波时间(ms)
-100	136.78	140.32
-50	134.45	137.89
0	133.42	136.78
50	133.78	136.24
100	135.21	138.45"""
    
    # 创建定位器
    locator = UnderwaterTargetLocalization(sound_speed=1500.0)
    
    # 运行完整分析
    print("=" * 60)
    print("水下目标探测与定位 - 问题1求解")
    print("=" * 60)
    print()
    
    results = locator.run_analysis(data_text, method='all')
    
    # 保存结果
    output = {
        "声速": locator.v,
        "数据点数": 5,
        "求解方法": list(results.keys()),
        "详细结果": results
    }
    
    print("=" * 60)
    print("分析完成!")
    print("=" * 60)
