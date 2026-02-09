import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import sympy as sp
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from scipy.linalg import lu, cholesky, qr, solve_triangular
import re

app = Flask(__name__)
CORS(app)


# ==================== UTILITAIRES ====================

def float_to_ieee754(num):
    """Convertit un nombre flottant en représentation IEEE 754"""
    import struct
    s = struct.pack('>f', num)
    bits = ''.join(f'{byte:08b}' for byte in s)
    sign = bits[0]
    exponent = bits[1:9]
    mantissa = bits[9:]
    return {
        'binary': bits,
        'sign': sign,
        'exponent': int(exponent, 2) - 127,
        'mantissa': '1.' + mantissa,
        'decimal': num
    }


def get_graph(func_str, a, b, sol=None, mode='root', iterations=None):
    """Génère un graphique pour visualiser les résultats"""
    plt.figure(figsize=(10, 6))
    try:
        # Préparation de la fonction
        x_sym = sp.Symbol('x')
        expr = sp.sympify(func_str.replace('^', '**'))
        f_lambda = sp.lambdify(x_sym, expr, 'numpy')

        x_vals = np.linspace(a - 1, b + 1, 400)
        y_vals = f_lambda(x_vals)

        plt.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x)')
        plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
        plt.axvline(0, color='gray', linestyle='--', alpha=0.5)
        plt.grid(True, alpha=0.3)

        if mode == 'root' and sol is not None:
            plt.scatter([sol], [0], color='red', s=200, zorder=5, marker='*', label=f'Racine: x = {sol:.6f}')

            # Tracer les itérations si disponibles
            if iterations:
                for i, it in enumerate(iterations[:10]):  # Max 10 points
                    x_it = it['x']
                    y_it = f_lambda(x_it)
                    plt.scatter([x_it], [y_it], color='orange', s=50, alpha=0.6, zorder=4)
                    if i < len(iterations) - 1:
                        x_next = iterations[i + 1]['x']
                        y_next = f_lambda(x_next)
                        plt.plot([x_it, x_next], [y_it, y_next], 'g--', alpha=0.3)

        elif mode == 'area':
            x_fill = np.linspace(a, b, 200)
            y_fill = f_lambda(x_fill)
            plt.fill_between(x_fill, 0, y_fill, alpha=0.3, color='blue', label='Aire intégrée')

        plt.xlabel('x', fontsize=12)
        plt.ylabel('f(x)', fontsize=12)
        plt.title(f'Graphique de f(x) = {func_str}', fontsize=14)
        plt.legend()
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception as e:
        print(f"Erreur graphique: {e}")
        plt.close()
        return None


# ==================== SYSTÈMES LINÉAIRES ====================

def parse_system_equations(system_text):
    """Parse un système d'équations texte vers matrice A et vecteur b"""
    lines = [l.strip() for l in system_text.strip().split('\n') if l.strip()]
    n = len(lines)
    A = np.zeros((n, n))
    b = np.zeros(n)

    variables = ['x', 'y', 'z', 'w', 'v', 't', 'u', 's', 'r', 'q']

    for i, line in enumerate(lines):
        # Séparer par '='
        parts = line.split('=')
        if len(parts) != 2:
            raise ValueError(f"Ligne {i + 1} mal formée: {line}")

        left = parts[0].strip()
        b[i] = float(parts[1].strip())

        # Parser le côté gauche
        left = left.replace(' ', '')

        for j, var in enumerate(variables[:n]):
            # Chercher les coefficients
            pattern = r'([+-]?\d*\.?\d*)\s*\*?\s*' + var
            matches = re.findall(pattern, left)

            if matches:
                coef = matches[0]
                if coef in ['', '+']:
                    coef = 1
                elif coef == '-':
                    coef = -1
                else:
                    coef = float(coef)
                A[i][j] = coef

    return A, b


def gauss_elimination(A, b):
    """Élimination de Gauss avec pivot partiel"""
    A = A.copy().astype(float)
    b = b.copy().astype(float)
    n = len(b)
    steps = []

    steps.append({
        'step': 1,
        'desc': 'Matrice augmentée initiale',
        'details': f'A = \n{A}\nb = {b}'
    })

    # Phase d'élimination
    for k in range(n - 1):
        # Pivot partiel
        max_idx = np.argmax(np.abs(A[k:n, k])) + k
        if max_idx != k:
            A[[k, max_idx]] = A[[max_idx, k]]
            b[[k, max_idx]] = b[[max_idx, k]]
            steps.append({
                'step': len(steps) + 1,
                'desc': f'Échange des lignes {k + 1} et {max_idx + 1}',
                'details': f'Pivot: A[{max_idx + 1},{k + 1}] = {A[k, k]:.4f}'
            })

        # Élimination
        for i in range(k + 1, n):
            if A[k, k] != 0:
                factor = A[i, k] / A[k, k]
                A[i, k:] -= factor * A[k, k:]
                b[i] -= factor * b[k]
                steps.append({
                    'step': len(steps) + 1,
                    'desc': f'Élimination L{i + 1} <- L{i + 1} - {factor:.4f} * L{k + 1}',
                    'details': f'Multiplicateur: {factor:.4f}'
                })

    # Substitution inverse
    x = np.zeros(n)
    steps.append({
        'step': len(steps) + 1,
        'desc': 'Début de la substitution inverse',
        'details': 'Résolution du système triangulaire supérieur'
    })

    for i in range(n - 1, -1, -1):
        if A[i, i] != 0:
            x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
            steps.append({
                'step': len(steps) + 1,
                'desc': f'x[{i + 1}] = {x[i]:.6f}',
                'details': f'Calculé depuis la ligne {i + 1}'
            })
        else:
            raise ValueError(f"Système singulier: pivot nul à la ligne {i + 1}")

    return x, steps


def lu_decomposition(A, b):
    """Décomposition LU avec résolution"""
    steps = []

    steps.append({
        'step': 1,
        'desc': 'Décomposition LU de A',
        'details': 'Factorisation A = PLU'
    })

    P, L, U = lu(A)

    steps.append({
        'step': 2,
        'desc': 'Matrices L et U obtenues',
        'details': f'L (triangulaire inf.):\n{L}\n\nU (triangulaire sup.):\n{U}'
    })

    # Résolution Ly = Pb
    y = solve_triangular(L, P @ b, lower=True)
    steps.append({
        'step': 3,
        'desc': 'Résolution de Ly = Pb',
        'details': f'y = {y}'
    })

    # Résolution Ux = y
    x = solve_triangular(U, y)
    steps.append({
        'step': 4,
        'desc': 'Résolution de Ux = y',
        'details': f'x = {x}'
    })

    return x, steps


def cholesky_decomposition(A, b):
    """Décomposition de Cholesky (matrices symétriques définies positives)"""
    steps = []

    # Vérification
    if not np.allclose(A, A.T):
        raise ValueError("La matrice n'est pas symétrique")

    steps.append({
        'step': 1,
        'desc': 'Vérification de la symétrie',
        'details': 'Matrice symétrique confirmée'
    })

    try:
        L = cholesky(A, lower=True)
        steps.append({
            'step': 2,
            'desc': 'Décomposition de Cholesky: A = LL^T',
            'details': f'L = \n{L}'
        })

        # Résolution Ly = b
        y = solve_triangular(L, b, lower=True)
        steps.append({
            'step': 3,
            'desc': 'Résolution de Ly = b',
            'details': f'y = {y}'
        })

        # Résolution L^T x = y
        x = solve_triangular(L.T, y)
        steps.append({
            'step': 4,
            'desc': 'Résolution de L^T x = y',
            'details': f'x = {x}'
        })

        return x, steps
    except np.linalg.LinAlgError:
        raise ValueError("La matrice n'est pas définie positive")


def qr_decomposition(A, b):
    """Décomposition QR"""
    steps = []

    steps.append({
        'step': 1,
        'desc': 'Décomposition QR de A',
        'details': 'Factorisation A = QR'
    })

    Q, R = qr(A)

    steps.append({
        'step': 2,
        'desc': 'Matrices Q et R obtenues',
        'details': f'Q (orthogonale):\n{Q}\n\nR (triangulaire sup.):\n{R}'
    })

    # Q^T b
    Qtb = Q.T @ b
    steps.append({
        'step': 3,
        'desc': 'Calcul de Q^T b',
        'details': f'Q^T b = {Qtb}'
    })

    # Résolution Rx = Q^T b
    x = solve_triangular(R, Qtb)
    steps.append({
        'step': 4,
        'desc': 'Résolution de Rx = Q^T b',
        'details': f'x = {x}'
    })

    return x, steps


def cramer_rule(A, b):
    """Règle de Cramer"""
    steps = []
    det_A = np.linalg.det(A)

    if abs(det_A) < 1e-10:
        raise ValueError("Système singulier (det(A) ≈ 0)")

    steps.append({
        'step': 1,
        'desc': 'Calcul du déterminant de A',
        'details': f'det(A) = {det_A:.6f}'
    })

    n = len(b)
    x = np.zeros(n)

    for i in range(n):
        A_i = A.copy()
        A_i[:, i] = b
        det_A_i = np.linalg.det(A_i)
        x[i] = det_A_i / det_A

        steps.append({
            'step': len(steps) + 1,
            'desc': f'Calcul de x[{i + 1}]',
            'details': f'det(A_{i + 1}) = {det_A_i:.6f}, x[{i + 1}] = {x[i]:.6f}'
        })

    return x, steps


def jacobi_method(A, b, tol=1e-6, max_iter=100):
    """Méthode itérative de Jacobi"""
    steps = []
    n = len(b)
    x = np.zeros(n)

    # Vérification de la convergence (diagonale dominante)
    diagonal_dominant = True
    for i in range(n):
        if abs(A[i, i]) < sum(abs(A[i, j]) for j in range(n) if j != i):
            diagonal_dominant = False
            break

    if not diagonal_dominant:
        steps.append({
            'step': 1,
            'desc': 'Avertissement',
            'details': 'La matrice n\'est pas à diagonale strictement dominante. La convergence n\'est pas garantie.'
        })

    steps.append({
        'step': len(steps) + 1,
        'desc': 'Initialisation',
        'details': f'x^(0) = {x}, tolérance = {tol}'
    })

    iterations_data = []

    for k in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            if A[i, i] != 0:
                s = sum(A[i, j] * x[j] for j in range(n) if j != i)
                x_new[i] = (b[i] - s) / A[i, i]
            else:
                raise ValueError(f"Élément diagonal nul à la ligne {i + 1}")

        error = np.linalg.norm(x_new - x, np.inf)
        iterations_data.append({
            'iter': k + 1,
            'x': x_new.copy().tolist(),
            'error': float(error),
            'fx': 0
        })

        if k < 5 or error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': f'Itération {k + 1}',
                'details': f'x^({k + 1}) = {x_new}, erreur = {error:.2e}'
            })

        if error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': 'Convergence atteinte',
                'details': f'Nombre d\'itérations: {k + 1}'
            })
            return x_new, steps, iterations_data

        x = x_new

    steps.append({
        'step': len(steps) + 1,
        'desc': 'Nombre maximal d\'itérations atteint',
        'details': f'Solution approximative après {max_iter} itérations'
    })

    return x, steps, iterations_data


def gauss_seidel_method(A, b, tol=1e-6, max_iter=100):
    """Méthode itérative de Gauss-Seidel"""
    steps = []
    n = len(b)
    x = np.zeros(n)

    steps.append({
        'step': 1,
        'desc': 'Initialisation (Gauss-Seidel)',
        'details': f'x^(0) = {x}, tolérance = {tol}'
    })

    iterations_data = []

    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            if A[i, i] != 0:
                s = sum(A[i, j] * x[j] for j in range(n) if j != i)
                x[i] = (b[i] - s) / A[i, i]
            else:
                raise ValueError(f"Élément diagonal nul à la ligne {i + 1}")

        error = np.linalg.norm(x - x_old, np.inf)
        iterations_data.append({
            'iter': k + 1,
            'x': x.copy().tolist(),
            'error': float(error),
            'fx': 0
        })

        if k < 5 or error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': f'Itération {k + 1}',
                'details': f'x^({k + 1}) = {x}, erreur = {error:.2e}'
            })

        if error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': 'Convergence atteinte',
                'details': f'Nombre d\'itérations: {k + 1}'
            })
            return x, steps, iterations_data

    return x, steps, iterations_data


# ==================== ÉQUATIONS NON-LINÉAIRES ====================

def dichotomie(func_str, a, b, tol=1e-6, max_iter=50):
    """Méthode de dichotomie"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    steps = []
    iterations = []

    fa = float(f(a))
    fb = float(f(b))

    steps.append({
        'step': 1,
        'desc': 'Vérification de l\'intervalle',
        'details': f'f({a}) = {fa:.6f}, f({b}) = {fb:.6f}'
    })

    if fa * fb > 0:
        raise ValueError("f(a) et f(b) doivent être de signes opposés")

    for i in range(max_iter):
        c = (a + b) / 2
        fc = float(f(c))
        error = (b - a) / 2

        iterations.append({
            'iter': i + 1,
            'x': float(c),
            'fx': float(fc),
            'error': float(error)
        })

        if i < 10:
            steps.append({
                'step': len(steps) + 1,
                'desc': f'Itération {i + 1}',
                'details': f'c = {c:.6f}, f(c) = {fc:.6f}, erreur = {error:.2e}'
            })

        if abs(fc) < tol or error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': 'Convergence',
                'details': f'Racine trouvée: x = {c:.8f}'
            })
            return c, steps, iterations

        if f(a) * fc < 0:
            b = c
        else:
            a = c

    return (a + b) / 2, steps, iterations


def newton_raphson(func_str, x0, tol=1e-6, max_iter=50):
    """Méthode de Newton-Raphson"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    # Dérivée
    df_expr = sp.diff(expr, x_sym)
    df = sp.lambdify(x_sym, df_expr, 'numpy')

    steps = []
    iterations = []

    steps.append({
        'step': 1,
        'desc': 'Initialisation',
        'details': f'x_0 = {x0}, f\'(x) = {df_expr}'
    })

    x = float(x0)
    for i in range(max_iter):
        fx = float(f(x))
        dfx = float(df(x))

        if abs(dfx) < 1e-10:
            raise ValueError(f"Dérivée nulle à x = {x}")

        x_new = x - fx / dfx
        error = abs(x_new - x)

        iterations.append({
            'iter': i + 1,
            'x': float(x_new),
            'fx': float(f(x_new)),
            'error': float(error)
        })

        if i < 10:
            steps.append({
                'step': len(steps) + 1,
                'desc': f'Itération {i + 1}',
                'details': f'x_{i + 1} = {x_new:.8f}, f(x) = {fx:.2e}, erreur = {error:.2e}'
            })

        if error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': 'Convergence',
                'details': f'Racine: x = {x_new:.8f} en {i + 1} itérations'
            })
            return x_new, steps, iterations

        x = x_new

    return x, steps, iterations


def secante(func_str, x0, x1, tol=1e-6, max_iter=50):
    """Méthode de la sécante"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    steps = []
    iterations = []

    x0 = float(x0)
    x1 = float(x1)

    steps.append({
        'step': 1,
        'desc': 'Initialisation',
        'details': f'x_0 = {x0}, x_1 = {x1}'
    })

    for i in range(max_iter):
        fx0 = float(f(x0))
        fx1 = float(f(x1))

        if abs(fx1 - fx0) < 1e-10:
            raise ValueError("Division par zéro")

        x2 = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        error = abs(x2 - x1)

        iterations.append({
            'iter': i + 1,
            'x': float(x2),
            'fx': float(f(x2)),
            'error': float(error)
        })

        if i < 10:
            steps.append({
                'step': len(steps) + 1,
                'desc': f'Itération {i + 1}',
                'details': f'x_{i + 2} = {x2:.8f}, erreur = {error:.2e}'
            })

        if error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': 'Convergence',
                'details': f'Racine: x = {x2:.8f}'
            })
            return x2, steps, iterations

        x0, x1 = x1, x2

    return x1, steps, iterations


def point_fixe(func_str, x0, tol=1e-6, max_iter=50):
    """Méthode du point fixe: x = g(x)"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    g = sp.lambdify(x_sym, expr, 'numpy')

    steps = []
    iterations = []

    x0 = float(x0)

    steps.append({
        'step': 1,
        'desc': 'Initialisation (Point Fixe)',
        'details': f'x_0 = {x0}, g(x) = {func_str}'
    })

    x = x0
    for i in range(max_iter):
        x_new = float(g(x))
        error = abs(x_new - x)

        iterations.append({
            'iter': i + 1,
            'x': float(x_new),
            'fx': float(x_new - x),
            'error': float(error)
        })

        if i < 10:
            steps.append({
                'step': len(steps) + 1,
                'desc': f'Itération {i + 1}',
                'details': f'x_{i + 1} = g(x_{i}) = {x_new:.8f}, erreur = {error:.2e}'
            })

        if error < tol:
            steps.append({
                'step': len(steps) + 1,
                'desc': 'Convergence',
                'details': f'Point fixe: x = {x_new:.8f}'
            })
            return x_new, steps, iterations

        x = x_new

    return x, steps, iterations


# ==================== INTÉGRATION ET EDO ====================

def simpson(func_str, a, b, n=100):
    """Méthode de Simpson pour l'intégration"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    steps = []

    if n % 2 == 1:
        n += 1

    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    steps.append({
        'step': 1,
        'desc': 'Subdivision de l\'intervalle',
        'details': f'[{a}, {b}] divisé en {n} sous-intervalles, h = {h:.6f}'
    })

    integral = (h / 3) * (y[0] + y[-1] + 4 * sum(y[1:-1:2]) + 2 * sum(y[2:-2:2]))

    steps.append({
        'step': 2,
        'desc': 'Application de la formule de Simpson',
        'details': f'I = (h/3)[f(a) + f(b) + 4Σf(x_impair) + 2Σf(x_pair)]'
    })

    steps.append({
        'step': 3,
        'desc': 'Résultat',
        'details': f'∫f(x)dx de {a} à {b} ≈ {integral:.8f}'
    })

    return float(integral), steps


def trapeze(func_str, a, b, n=100):
    """Méthode des trapèzes"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    steps = []
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    steps.append({
        'step': 1,
        'desc': 'Subdivision (Trapèzes)',
        'details': f'{n} trapèzes, h = {h:.6f}'
    })

    integral = (h / 2) * (y[0] + y[-1] + 2 * sum(y[1:-1]))

    steps.append({
        'step': 2,
        'desc': 'Résultat',
        'details': f'∫f(x)dx ≈ {integral:.8f}'
    })

    return float(integral), steps


def rectangles(func_str, a, b, n=100):
    """Méthode des rectangles"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    steps = []
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x[:-1])

    steps.append({
        'step': 1,
        'desc': 'Méthode des rectangles',
        'details': f'{n} rectangles, h = {h:.6f}'
    })

    integral = h * sum(y)

    steps.append({
        'step': 2,
        'desc': 'Résultat',
        'details': f'∫f(x)dx ≈ {integral:.8f}'
    })

    return float(integral), steps


def euler_method(func_str, a, b, y0=0, n=100):
    """Méthode d'Euler pour EDO y' = f(x, y)"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    steps = []
    h = (b - a) / n
    x_vals = np.linspace(a, b, n + 1)
    y_vals = np.zeros(n + 1)
    y_vals[0] = y0

    steps.append({
        'step': 1,
        'desc': 'Initialisation (Euler)',
        'details': f'y({a}) = {y0}, h = {h:.6f}'
    })

    for i in range(n):
        y_vals[i + 1] = y_vals[i] + h * float(f(x_vals[i]))

    steps.append({
        'step': 2,
        'desc': 'Intégration complétée',
        'details': f'y({b}) ≈ {y_vals[-1]:.8f}'
    })

    return float(y_vals[-1]), steps


def runge_kutta_4(func_str, a, b, y0=0, n=100):
    """Méthode de Runge-Kutta d'ordre 4"""
    x_sym = sp.Symbol('x')
    expr = sp.sympify(func_str.replace('^', '**'))
    f = sp.lambdify(x_sym, expr, 'numpy')

    steps = []
    h = (b - a) / n
    x_vals = np.linspace(a, b, n + 1)
    y_vals = np.zeros(n + 1)
    y_vals[0] = y0

    steps.append({
        'step': 1,
        'desc': 'Initialisation (RK4)',
        'details': f'y({a}) = {y0}, h = {h:.6f}'
    })

    for i in range(n):
        x = x_vals[i]
        y = y_vals[i]

        k1 = h * float(f(x))
        k2 = h * float(f(x + h / 2))
        k3 = h * float(f(x + h / 2))
        k4 = h * float(f(x + h))

        y_vals[i + 1] = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6

    steps.append({
        'step': 2,
        'desc': 'Intégration RK4 complétée',
        'details': f'y({b}) ≈ {y_vals[-1]:.8f}'
    })

    return float(y_vals[-1]), steps


# ==================== ROUTES FLASK ====================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/solve', methods=['POST'])
def solve():
    try:
        data = request.json
        module = data.get('module')
        method = data.get('method')

        result = {
            'success': True,
            'module': module,
            'method': method
        }

        # ==================== SYSTÈMES LINÉAIRES ====================
        if module == 'linear':
            input_type = data.get('inputType', 'matrix')

            if input_type == 'matrix':
                A = np.array(eval(data['matrixA']), dtype=float)
                b = np.array(eval(data['vectorB']), dtype=float)
            else:
                system_text = data['systemText']
                A, b = parse_system_equations(system_text)

            # Métriques
            result['metrics'] = {
                'determinant': float(np.linalg.det(A)),
                'condition': float(np.linalg.cond(A)),
                'norm': float(np.linalg.norm(A)),
                'rank': int(np.linalg.matrix_rank(A))
            }

            # Résolution selon la méthode
            if method == 'gauss':
                x, steps = gauss_elimination(A, b)
                result['iterations'] = []
            elif method == 'lu':
                x, steps = lu_decomposition(A, b)
                result['iterations'] = []
            elif method == 'cholesky':
                x, steps = cholesky_decomposition(A, b)
                result['iterations'] = []
            elif method == 'qr':
                x, steps = qr_decomposition(A, b)
                result['iterations'] = []
            elif method == 'cramer':
                x, steps = cramer_rule(A, b)
                result['iterations'] = []
            elif method == 'jacobi':
                x, steps, iterations_data = jacobi_method(A, b)
                result['iterations'] = iterations_data
                result['metrics']['num_iterations'] = len(iterations_data)
            elif method == 'gauss-seidel':
                x, steps, iterations_data = gauss_seidel_method(A, b)
                result['iterations'] = iterations_data
                result['metrics']['num_iterations'] = len(iterations_data)
            else:
                return jsonify({'success': False, 'error': 'Méthode inconnue'}), 400

            result['solution'] = x.tolist()
            result['steps'] = steps

            # IEEE 754 pour le premier élément
            if data.get('ieee754', False) and len(x) > 0:
                result['ieee754'] = float_to_ieee754(float(x[0]))

        # ==================== ÉQUATIONS NON-LINÉAIRES ====================
        elif module == 'nonlinear':
            func_str = data['func']
            a = float(data.get('a', 0))
            b = float(data.get('b', 2))
            x0 = float(data.get('x0', 1))
            x1 = float(data.get('x1', 1.5))
            tol = float(data.get('tolerance', 1e-6))
            max_iter = int(data.get('maxIter', 50))

            if method == 'dichotomie':
                sol, steps, iterations = dichotomie(func_str, a, b, tol, max_iter)
            elif method == 'newton':
                sol, steps, iterations = newton_raphson(func_str, x0, tol, max_iter)
            elif method == 'secante':
                sol, steps, iterations = secante(func_str, x0, x1, tol, max_iter)
            elif method == 'point-fixe':
                sol, steps, iterations = point_fixe(func_str, x0, tol, max_iter)
            elif method == 'brent':
                from scipy.optimize import brentq
                x_sym = sp.Symbol('x')
                expr = sp.sympify(func_str.replace('^', '**'))
                f = sp.lambdify(x_sym, expr, 'numpy')
                sol = float(brentq(f, a, b))
                steps = [{'step': 1, 'desc': 'Méthode de Brent', 'details': f'Racine: {sol:.8f}'}]
                iterations = [{'iter': 1, 'x': float(sol), 'fx': 0, 'error': 0}]
            else:
                return jsonify({'success': False, 'error': 'Méthode inconnue'}), 400

            result['solution'] = float(sol)
            result['steps'] = steps
            result['iterations'] = iterations
            result['convergenceRate'] = 'Quadratique' if method == 'newton' else 'Linéaire'

            # Graphique
            plot_b64 = get_graph(func_str, a, b, sol, 'root', iterations)
            if plot_b64:
                result['plot'] = plot_b64

        # ==================== INTÉGRATION ET EDO ====================
        elif module == 'calculus':
            func_str = data['func']
            a = float(data.get('a', 0))
            b = float(data.get('b', 3.14159))
            n = int(data.get('steps', 100))
            y0 = float(data.get('y0', 0))

            if method == 'simpson':
                sol, steps = simpson(func_str, a, b, n)
            elif method == 'trapeze':
                sol, steps = trapeze(func_str, a, b, n)
            elif method == 'rectangle':
                sol, steps = rectangles(func_str, a, b, n)
            elif method == 'euler':
                sol, steps = euler_method(func_str, a, b, y0, n)
            elif method == 'rk4':
                sol, steps = runge_kutta_4(func_str, a, b, y0, n)
            else:
                return jsonify({'success': False, 'error': 'Méthode inconnue'}), 400

            result['solution'] = float(sol)
            result['steps'] = steps

            # Graphique
            plot_b64 = get_graph(func_str, a, b, mode='area')
            if plot_b64:
                result['plot'] = plot_b64

        else:
            return jsonify({'success': False, 'error': 'Module inconnu'}), 400

        return jsonify(result)

    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 400


@app.route('/chat', methods=['POST'])
def chat():
    """Endpoint pour l'assistant IA (simulation)"""
    try:
        data = request.json
        user_message = data.get('message', '').lower()
        provider = data.get('provider', 'claude')

        responses = {
            'convergence': "La convergence d'une méthode itérative dépend du rayon spectral de la matrice d'itération. Pour Jacobi et Gauss-Seidel, la matrice doit être à diagonale strictement dominante.",
            'condition': "Le nombre de conditionnement mesure la sensibilité du système aux erreurs. Un cond(A) > 10^10 indique un système mal conditionné où les erreurs d'arrondi seront amplifiées.",
            'newton': "Newton-Raphson a une convergence quadratique : le nombre de chiffres corrects double à chaque itération près de la racine. Mais attention : si f'(x) = 0, la méthode peut diverger.",
            'cholesky': "Cholesky est 2 fois plus rapide que LU car elle exploite la symétrie. Elle nécessite O(n³/3) opérations au lieu de O(2n³/3) pour LU.",
            'simpson': "Simpson est d'ordre 4 : l'erreur décroît comme h⁴. C'est pourquoi elle est bien plus précise que les trapèzes (ordre 2) pour le même nombre de subdivisions."
        }

        response_text = "Je peux vous aider avec toutes vos questions sur l'analyse numérique. N'hésitez pas à me poser des questions spécifiques sur les méthodes, la convergence, les erreurs, etc."

        for keyword, resp in responses.items():
            if keyword in user_message:
                response_text = resp
                break

        return jsonify({
            'success': True,
            'response': response_text,
            'provider': provider
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)