import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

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

if __name__ == "__main__":
    print("Запуск Задания 1...")
    
    y0 = [np.pi/2, np.pi/2, 0, 0] 
    t_span = (0, 10)
    t_eval = np.linspace(t_span[0], t_span[1], 500)

    sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval, method='RK45')
    
    x1, y1, x2, y2 = to_cartesian(sol.y[0], sol.y[1])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(x2, y2, 'b-', label='Траектория m2')
    ax.set_aspect('equal')
    ax.set_title("Траектория нижнего груза")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    plt.show() 


    fig_anim, ax_anim = plt.subplots(figsize=(6, 6))
    ax_anim.set_xlim(-(L1+L2)*1.2, (L1+L2)*1.2)
    ax_anim.set_ylim(-(L1+L2)*1.2, (L1+L2)*1.2)
    ax_anim.set_aspect('equal')
    ax_anim.set_title("Анимация двойного маятника")
    ax_anim.grid(True)

    line, = ax_anim.plot([], [], 'o-', lw=2, color='black')
    trace, = ax_anim.plot([], [], '-', lw=1, color='red', alpha=0.5)

    def init():
        line.set_data([], [])
        trace.set_data([], [])
        return line, trace

    def update(frame):
        line.set_data([0, x1[frame], x2[frame]], [0, y1[frame], y2[frame]])
        trace.set_data(x2[:frame], y2[:frame])
        return line, trace

    ani = FuncAnimation(fig_anim, update, frames=len(t_eval), init_func=init, blit=True, interval=20)
    plt.show()