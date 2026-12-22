import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import solve_ivp

m1 = 1.0
m2 = 1.0
L1 = 1.0
L2 = 1.0
g = 9.81

t0 = 0.0
t1 = 20.0
N = 1000

rtol = 1e-8
atol = 1e-8

time = np.linspace(t0, t1, N)


def right_part(t, y):
    theta1, omega1, theta2, omega2 = y

    delta = theta1 - theta2
    denominator = 2 * m1 + m2 - m2 * np.cos(2 * delta)

    dtheta1 = omega1

    domega1 = (
        -g * (2 * m1 + m2) * np.sin(theta1)
        - m2 * g * np.sin(theta1 - 2 * theta2)
        - 2 * np.sin(delta) * m2
        * (omega2**2 * L2 + omega1**2 * L1 * np.cos(delta))
    ) / (L1 * denominator)

    dtheta2 = omega2

    domega2 = (
        2 * np.sin(delta)
        * (
            omega1**2 * L1 * (m1 + m2)
            + g * (m1 + m2) * np.cos(theta1)
            + omega2**2 * L2 * m2 * np.cos(delta)
        )
    ) / (L2 * denominator)

    return [dtheta1, domega1, dtheta2, domega2]


def get_coordinates(solution):
    theta1 = solution.y[0]
    theta2 = solution.y[2]

    x1 = L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)

    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)

    return x1, y1, x2, y2


def get_energy(solution):
    theta1 = solution.y[0]
    omega1 = solution.y[1]
    theta2 = solution.y[2]
    omega2 = solution.y[3]

    kinetic = (
        0.5 * (m1 + m2) * L1**2 * omega1**2
        + 0.5 * m2 * L2**2 * omega2**2
        + m2 * L1 * L2 * omega1 * omega2
        * np.cos(theta1 - theta2)
    )

    potential = (
        -(m1 + m2) * g * L1 * np.cos(theta1)
        - m2 * g * L2 * np.cos(theta2)
    )

    return kinetic + potential


y0 = [np.pi / 2, 0.0, np.pi / 2 + 0.01, 0.0]

solution = solve_ivp(
    right_part,
    (t0, t1),
    y0,
    method="RK45",
    t_eval=time,
    rtol=rtol,
    atol=atol
)

if not solution.success:
    raise RuntimeError("Не удалось решить задачу: " + solution.message)

x1, y1, x2, y2 = get_coordinates(solution)

plt.figure(figsize=(7, 7))
plt.plot(x2, y2, label="Траектория нижнего груза")
plt.scatter([0, x1[0], x2[0]], [0, y1[0], y2[0]],
            label="Начальное положение")
plt.xlabel("x, м")
plt.ylabel("y, м")
plt.title("Траектория нижнего груза двойного маятника")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("trajectory.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.set_aspect("equal")
ax.set_xlabel("x, м")
ax.set_ylabel("y, м")
ax.set_title("Движение двойного маятника")
ax.grid(True)

rods, = ax.plot([], [], "o-", linewidth=3, markersize=8)
trace, = ax.plot([], [], linewidth=1, alpha=0.7)


def animate(frame):
    rods.set_data(
        [0, x1[frame], x2[frame]],
        [0, y1[frame], y2[frame]]
    )

    trace.set_data(x2[:frame + 1], y2[:frame + 1])

    return rods, trace


animation = FuncAnimation(
    fig,
    animate,
    frames=range(0, N, 25),
    interval=20,
    blit=True
)

animation.save("double_pendulum.gif", writer=PillowWriter(fps=15), dpi=60)
plt.close(fig)

delta_initial = 1e-6

y0_A = [np.pi / 2, 0.0, np.pi / 2 + 0.01, 0.0]
y0_B = [np.pi / 2, 0.0, np.pi / 2 + 0.01 + delta_initial, 0.0]

solution_A = solve_ivp(
    right_part, (t0, t1), y0_A,
    method="RK45", t_eval=time,
    rtol=1e-8, atol=1e-8
)

solution_B = solve_ivp(
    right_part, (t0, t1), y0_B,
    method="RK45", t_eval=time,
    rtol=1e-8, atol=1e-8
)

if not solution_A.success or not solution_B.success:
    raise RuntimeError("Ошибка при решении для начальных условий A или B")

x1_A, y1_A, x2_A, y2_A = get_coordinates(solution_A)
x1_B, y1_B, x2_B, y2_B = get_coordinates(solution_B)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

axes[0].plot(x2_A, y2_A)
axes[0].set_title("Случай A: theta2(0) = pi/2 + 0.01")
axes[0].set_xlabel("x, м")
axes[0].set_ylabel("y, м")
axes[0].grid(True)
axes[0].set_aspect("equal", adjustable="box")

axes[1].plot(x2_B, y2_B)
axes[1].set_title("Случай B: theta2(0) = pi/2 + 0.01 + 1e-6")
axes[1].set_xlabel("x, м")
axes[1].grid(True)
axes[1].set_aspect("equal", adjustable="box")

fig.suptitle("Сравнение траекторий нижнего груза")
fig.tight_layout()
fig.savefig("instability_comparison.png", dpi=150)
plt.close(fig)

energy_A = get_energy(solution_A)
relative_energy_error = np.abs(energy_A - energy_A[0]) / abs(energy_A[0])

plt.figure(figsize=(8, 5))
plt.plot(time, relative_energy_error)
plt.xlabel("Время, с")
plt.ylabel("|E(t) - E(0)| / |E(0)|")
plt.title("Относительное изменение механической энергии (случай A)")
plt.grid(True)
plt.tight_layout()
plt.savefig("energy_error.png", dpi=150)

solution_A_rough = solve_ivp(
    right_part, (t0, t1), y0_A,
    method="RK45", t_eval=time,
    rtol=1e-5, atol=1e-5
)

energy_A_rough = get_energy(solution_A_rough)
relative_energy_error_rough = (
    np.abs(energy_A_rough - energy_A_rough[0]) / abs(energy_A_rough[0])
)

print("----- РЕЗУЛЬТАТЫ -----")
print("Расчёт выполнен методом RK45.")
print("Количество точек:", N)
print("Точность основного расчёта: rtol = atol = 1e-8")
print("Максимальное относительное изменение энергии при 1e-8:",
      np.max(relative_energy_error))
print("Максимальное относительное изменение энергии при 1e-5:",
      np.max(relative_energy_error_rough))
print("Начальное отличие углов theta2:", delta_initial)
print("Максимальное расхождение угловых координат A и B:",
      np.max(np.sqrt(
          (solution_A.y[0] - solution_B.y[0])**2
          + (solution_A.y[2] - solution_B.y[2])**2
      )))
print()
print("Созданы файлы:")
print("1. trajectory.png")
print("2. double_pendulum.gif")
print("3. instability_comparison.png")
print("4. energy_error.png")

plt.show()