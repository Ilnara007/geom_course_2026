def f(x):
    return x**3 - x - 2

def bisection(a, b, eps):
    fa = f(a)
    fb = f(b)

    if fa == 0:
        print("Найденный корень:", a)
        return a
    if fb == 0:
        print("Найденный корень:", b)
        return b
    if fa * fb > 0:
        print("На данном отрезке нет гарантированного корня")
        return None

    iteration = 0
    c = (a + b) / 2  # начальное значение, чтобы c всегда была определена

    while b - a >= eps:
        c = (a + b) / 2
        fc = f(c)
        iteration += 1

        if fc == 0 or abs(fc) < eps:
            break

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    print("Количество итераций:", iteration)
    print("Найденный корень:", c)
    print("Значение функции:", f(c))

    return c

a = float(input("Введите левую границу a: "))
b = float(input("Введите правую границу b: "))
eps = float(input("Введите точность eps: "))

if eps <= 0:
    print("Точность должна быть положительной")
elif a >= b:
    print("Ошибка: a должно быть меньше b")
else:
    bisection(a, b, eps)