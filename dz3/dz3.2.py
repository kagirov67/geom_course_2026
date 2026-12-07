import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# ПАРАМЕТРЫ СИСТЕМЫ (Замените на свои из таблицы!)
# ==========================================
L1, L2 = 1.0, 1.0      
m1, m2 = 1.0, 1.0      
g = 9.81               

def rhs(t, y):
    th1, th2, w1, w2 = y
    delta = th2 - th1
    den1 = (m1 + m2) * L1 - m2 * L1 * np.cos(delta)**2
    den2 = (L2 / L1) * den1

    dw1 = (m2 * L1 * w1**2 * np.sin(delta) * np.cos(delta)
           + m2 * g * np.sin(th2) * np.cos(delta)
           + m2 * L2 * w2**2 * np.sin(delta)
           - (m1 + m2) * g * np.sin(th1)) / den1
           
    dw2 = (-m2 * L2 * w2**2 * np.sin(delta) * np.cos(delta)
           + (m1 + m2) * (g * np.sin(th1) * np.cos(delta) - L1 * w1**2 * np.sin(delta) - g * np.sin(th2))) / den2

    return [w1, w2, dw1, dw2]

def to_cartesian(th1, th2):
    x1 = L1 * np.sin(th1)
    y1 = -L1 * np.cos(th1)
    x2 = x1 + L2 * np.sin(th2)
    y2 = y1 - L2 * np.cos(th2)
    return x1, y1, x2, y2

# ==========================================
# РЕШЕНИЕ ЗАДАЧИ 2
# ==========================================
if __name__ == "__main__":
    print("Запуск Задания 2...")
    
    # 1. Начальные условия с малой разницей
    delta_val = 1e-6
    y0_A = [np.pi/2, np.pi/2, 0, 0]
    y0_B = [np.pi/2, np.pi/2 + delta_val, 0, 0]

    t_span = (0, 20) 
    t_eval = np.linspace(t_span[0], t_span[1], 1000)

    sol_A = solve_ivp(rhs, t_span, y0_A, t_eval=t_eval, method='RK45')
    sol_B = solve_ivp(rhs, t_span, y0_B, t_eval=t_eval, method='RK45')

    x1_A, y1_A, x2_A, y2_A = to_cartesian(sol_A.y[0], sol_A.y[1])
    x1_B, y1_B, x2_B, y2_B = to_cartesian(sol_B.y[0], sol_B.y[1])

    # 2. Две картинки рядом (траектории)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    
    ax1.plot(x2_A, y2_A, 'b-')
    ax1.set_title(rf"Случай A: $\theta_2(0) = \pi/2$")
    ax1.set_aspect('equal')
    ax1.grid(True)

    ax2.plot(x2_B, y2_B, 'r-')
    ax2.set_title(rf"Случай B: $\theta_2(0) = \pi/2 + 10^{{-6}}$")
    ax2.set_aspect('equal')
    ax2.grid(True)
    
    plt.suptitle("Сравнение траекторий (Хаос)")
    plt.show() # Закройте это окно, чтобы перейти к графику энергии

    # 3. Проверка сохранения энергии
    def calc_energy(sol):
        th1, th2, w1, w2 = sol.y
        T = 0.5 * (m1 + m2) * L1**2 * w1**2 + 0.5 * m2 * L2**2 * w2**2 + m2 * L1 * L2 * w1 * w2 * np.cos(th1 - th2)
        U = -(m1 + m2) * g * L1 * np.cos(th1) - m2 * g * L2 * np.cos(th2)
        return T + U

    E_A = calc_energy(sol_A)
    E0 = E_A[0]
    
    rel_energy_change = np.abs((E_A - E0) / E0)

    # Запуск с высокой точностью
    sol_A_highprec = solve_ivp(rhs, t_span, y0_A, t_eval=t_eval, method='RK45', rtol=1e-5, atol=1e-5)
    E_A_high = calc_energy(sol_A_highprec)
    rel_energy_change_high = np.abs((E_A_high - E_A_high[0]) / E_A_high[0])

    fig2, ax_e = plt.subplots(figsize=(8, 5))
    ax_e.semilogy(sol_A.t, rel_energy_change, label='Стандартная точность (rtol=1e-3)')
    ax_e.semilogy(sol_A.t, rel_energy_change_high, label='Высокая точность (rtol=1e-5)')
    ax_e.set_xlabel("Время t")
    ax_e.set_ylabel("Относительное изменение энергии |ΔE/E0|")
    ax_e.set_title("Проверка сохранения энергии")
    ax_e.legend()
    ax_e.grid(True)
    plt.show()