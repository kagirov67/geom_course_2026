
import sympy as sp


x = sp.Symbol('x')


equation = input("Введите функцию f(x): ")
f_expr = sp.sympify(equation)
f = sp.lambdify(x, f_expr, modules=['math'])


a = float(input("Введите левую границу отрезка a: "))
b = float(input("Введите правую границу отрезка b: "))
eps = float(input("Введите точность eps: "))

if eps <= 0 or a >= b:
    print("Ошибка: проверьте границы отрезка и точность!")

elif f(a) * f(b) > 0:
    print("На концах отрезка функция имеет одинаковые знаки.")
    print("Метод бисекции применить нельзя.")

else:
    iteration = 0


    while (b - a) / 2 > eps:
        c = (a + b) / 2
        iteration += 1

        if f(c) == 0:
            break

        if f(a) * f(c) < 0:
            b = c
        else:
            a = c

    root = (a + b) / 2

    print("\nРезультаты решения:")
    print("Найденный корень:", root)
    print("Значение функции:", f(root))
    print("Количество итераций:", iteration)
    print("Заданная точность:", eps)
