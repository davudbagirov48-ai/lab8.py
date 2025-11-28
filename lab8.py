"""
Лабораторна робота №8
Інтерполяція сплайнами (кубічний сплайн)
Варіант 2
Виконав: Багіров Давуд
Група: 2-8 (фіт)
Країна: Україна
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline


def main():
    # -------------------------------
    # 1. Вхідні дані (варіант 2)
    # -------------------------------
    x = np.array([1.0, 1.3, 1.7, 2.2, 2.8])
    y = np.array([2.95, 3.89, 1.54, 3.38, 2.33])

    print("=== ВУЗЛИ ІНТЕРПОЛЯЦІЇ ===")
    for xi, yi in zip(x, y):
        print(f"x={xi:.3f}   y={yi:.5f}")

    # -------------------------------
    # 2. Побудова кубічного сплайна
    # -------------------------------
    cs = CubicSpline(x, y, bc_type='natural')

    # Перевірка значень у вузлах
    print("\n=== Перевірка значень у вузлах ===")
    y_nodes = cs(x)
    for xi, yi_true, yi_spline in zip(x, y, y_nodes):
        print(
            f"x={xi:.3f}    y_true={yi_true:.5f}    y_spline={yi_spline:.5f}    diff={yi_spline - yi_true:.2e}"
        )

    # -------------------------------
    # 3. Коефіцієнти сплайна
    # -------------------------------
    print("\n=== Коефіцієнти кусочних кубічних поліномів (S(t)) ===")
    coefs = cs.c  # c3, c2, c1, c0
    intervals = [(x[i], x[i + 1]) for i in range(len(x) - 1)]

    for i, (a, b) in enumerate(intervals):
        c3, c2, c1, c0 = coefs[:, i]
        print(f"\n--- Інтервал {i+1}: [{a}, {b}] ---")
        print(f"S(t) = {c3:.6e} * t^3 + {c2:.6e} * t^2 + {c1:.6e} * t + {c0:.6e}")
        print(f"де t = x - {a}")

    # -------------------------------
    # 4. Графіки сплайна
    # -------------------------------
    x_fine = np.linspace(x[0], x[-1], 800)
    y_fine = cs(x_fine)
    y1_fine = cs(x_fine, 1)   # перша похідна
    y2_fine = cs(x_fine, 2)   # друга похідна

    # Основний графік
    plt.figure(figsize=(10, 6))
    plt.plot(x_fine, y_fine, label='Кубічний сплайн', linewidth=2)
    plt.plot(x, y, 'o', label='Вузли', markersize=8)
    plt.grid(True)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Інтерполяція кубічним сплайном — Варіант 2")
    plt.legend()
    plt.savefig("spline_main_plot.png", dpi=200)
    plt.show()

    # Перша похідна
    plt.figure(figsize=(10, 4))
    plt.plot(x_fine, y1_fine, label="S'(x) — перша похідна")
    plt.axhline(0, color='gray', linewidth=0.5)
    plt.grid(True)
    plt.legend()
    plt.title("Перша похідна сплайна")
    plt.savefig("spline_first_derivative.png", dpi=200)
    plt.show()

    # Друга похідна
    plt.figure(figsize=(10, 4))
    plt.plot(x_fine, y2_fine, label="S''(x) — друга похідна")
    plt.axhline(0, color='gray', linewidth=0.5)
    plt.grid(True)
    plt.legend()
    plt.title("Друга похідна сплайна")
    plt.savefig("spline_second_derivative.png", dpi=200)
    plt.show()

    # -------------------------------
    # 5. Перевірки гладкості
    # -------------------------------
    print("\n=== Друга похідна у вузлах (перевірка гладкості) ===")
    for xi in x:
        print(f"x={xi:.3f}   S''(x)={cs(xi,2):.6f}")

    print("\nГрафіки збережено:")
    print(" - spline_main_plot.png")
    print(" - spline_first_derivative.png")
    print(" - spline_second_derivative.png")
    print("\nВсе виконано успішно!")


if __name__ == "__main__":
    main()
