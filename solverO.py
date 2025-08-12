import re
import glob
import logging

import sympy as sym
#from keras.models import model_from_json
from tensorflow.keras.models import model_from_json, Sequential
import numpy as np
import cv2
from segmentation import segment_image, segment_lines


def show_image(img):
    cv2.imshow("preview", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def load_model():
    _ = Sequential()

    with open("Models/solver_model.json", 'r') as json_file:
        solver_model = model_from_json(json_file.read())
    solver_model.load_weights("Models/solver_model_weights.h5")

    return solver_model


def extract(img):
    """Extract mathematical expression from an image."""
    try:
        solver_model = load_model()
        segmented_symbols = segment_image(img)

        if not segmented_symbols:
            raise ValueError("No symbols detected in the image")

        classes = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', '-', '*', '=', 'x', 'y']
        expression = ""
        for symbol in segmented_symbols:
            symbol = np.array(symbol).astype('float32')
            if symbol.shape != (28, 28):  # Ensure correct shape
                symbol = cv2.resize(symbol, (28, 28))
            symbol = symbol.reshape((1, 28, 28, 1)) / 255
            result = solver_model.predict(symbol).argmax()
            if result >= len(classes):
                raise ValueError(f"Invalid prediction index: {result}")
            expression += classes[result]

        if not expression:
            raise ValueError("Empty expression extracted")
        
        logging.info("Extracted expression: %s", expression)
        return expression
    except Exception as e:
        logging.error("Error extracting expression: %s", str(e))
        raise



def extract_linear_equations(img):
    lines = segment_lines(img)

    equations = ""
    for line in lines:
        equations += extract(line) + '\n'

    return equations[:-1]


def solve_expression(expression):
    solution = str(eval(expression))

    return solution


def solve_linear_equation(equation):
    equation = re.sub(r"(\d)(x)", r"\1*\2", equation)
    equation = re.sub(r"(x)(\d)", r"\1**\2", equation)

    expression, value = equation.split('=')
    equation_string = expression + '=' + value

    expression = sym.sympify(expression)
    equation = sym.Eq(expression, int(value))

    roots = sym.solve(equation)

    solution = ""
    for root in roots:
        solution += "x = " + str(root).replace("I", "i") + ",\n"

    return equation_string, solution[:-2]


def solve_linear_system(equations):
    equations = equations.split("\n")
    x, y = sym.symbols('x y')

    system = []
    for equation in equations:
        equation = re.sub(r"(\d)(x)", r"\1*\2", equation)
        equation = re.sub(r"(\d)(y)", r"\1*\2", equation)

        expression, value = equation.split('=')
        expression = sym.sympify(expression)

        equation = sym.Eq(expression, int(value))

        system.append(equation)

    solutions = sym.linsolve(system, x, y)
    if solutions:
        solution = f"x = {solutions.args[0][0]},\ny = {solutions.args[0][1]}"

        return solution
    else:
        return "No Solution"


def differentiate(equation):
    """Compute the derivative of an expression."""
    try:
        x = sym.symbols('x')
        equation = re.sub(r"(\d)(x)", r"\1*\2", equation)
        equation = re.sub(r"(x)(\d)", r"\1**\2", equation)

        equation = sym.sympify(equation)
        solution = str(sym.diff(equation, x))

        logging.info("Differentiated %s: %s", equation, solution)
        return solution
    except (sym.SympifyError, ValueError, TypeError) as e:
        logging.error("Invalid equation for differentiation: %s", str(e))
        raise ValueError(f"Invalid equation for differentiation: {equation}")
    except Exception as e:
        logging.error("Error differentiating equation: %s", str(e))
        raise

def solve_cubic_equation(equation):
    """
    Robust cubic equation solver that handles various formats and edge cases.
    
    Args:
        equation (str): Cubic equation string like "2x^3 + 3x^2 - 5x + 1 = 0"
    
    Returns:
        tuple: (formatted_equation, solution_string)
    """
    try:
        x = sym.symbols('x')
        
        # Store original for logging
        original_equation = equation
        
        # Step 1: Handle different power notations
        equation = equation.replace('^', '**')  # Convert ^ to **
        equation = equation.replace('X', 'x')   # Handle capital X
        
        # Step 2: Insert multiplication between coefficients and variables
        # Handle cases like: 2x, 3x^2, 5x^3
        equation = re.sub(r'(\d)(x)', r'\1*\2', equation)
        
        # Step 3: Handle power notation - convert x2, x3 to x**2, x**3
        equation = re.sub(r'(x)([2-9]\d*)', r'\1**\2', equation)
        
        # Step 4: Handle special cases like -x (convert to -1*x)
        equation = re.sub(r'(^|[+=\-\s])(-?)x(?!\*)', r'\1\g<2>1*x', equation)
        
        # Step 5: Clean up extra spaces
        equation = re.sub(r'\s+', '', equation)
        
        # Step 6: Split equation at equals sign
        if '=' not in equation:
            raise ValueError("Equation must contain '=' sign")
            
        lhs, rhs = equation.split('=', 1)  # Split only on first =
        
        if not lhs.strip() or not rhs.strip():
            raise ValueError("Both sides of equation must be non-empty")
        
        # Step 7: Parse both sides with sympy
        try:
            lhs_expr = sym.sympify(lhs)
            rhs_expr = sym.sympify(rhs)
        except (sym.SympifyError, TypeError) as e:
            raise ValueError(f"Could not parse equation: {e}")
        
        # Step 8: Create sympy equation and solve
        eq = sym.Eq(lhs_expr, rhs_expr)
        roots = sym.solve(eq, x)
        
        # Step 9: Validate that we have a cubic equation
        polynomial = lhs_expr - rhs_expr
        degree = sym.degree(polynomial, x)
        
        if degree > 3:
            logging.warning(f"Equation degree ({degree}) is higher than cubic")
        elif degree < 1:
            raise ValueError("Not a valid polynomial equation in x")
        
        # Step 10: Format solutions
        if not roots:
            solution = "No real solutions"
        else:
            # Handle different types of roots
            formatted_roots = []
            for root in roots:
                if root.is_real:
                    # Simplify real roots
                    root_simplified = sym.simplify(root)
                    formatted_roots.append(str(root_simplified))
                else:
                    # Handle complex roots, replace I with i
                    root_str = str(root).replace('I', 'i')
                    formatted_roots.append(root_str)
            
            if len(formatted_roots) == 1:
                solution = f"x = {formatted_roots[0]}"
            else:
                solution = "x = " + ", ".join(formatted_roots)
        
        # Step 11: Return formatted equation and solution
        formatted_equation = f"{lhs} = {rhs}"
        
        logging.info(f"Solved cubic equation: {original_equation} -> {solution}")
        return formatted_equation, solution
        
    except ValueError as e:
        logging.error(f"ValueError in cubic solver: {e}")
        raise ValueError(f"Invalid cubic equation: {e}")
    except Exception as e:
        logging.error(f"Unexpected error in cubic solver: {e}")
        raise ValueError(f"Could not solve cubic equation: {e}")

# def solve_quadratic_equation(equation):
#     x = sym.symbols('x')
#     equation = re.sub(r"(\d)(x)", r"\1*\2", equation)
#     equation = re.sub(r"(x)(\d)", r"\1**\2", equation)
#     lhs, rhs = equation.split("=")
#     eq = sym.Eq(sym.sympify(lhs), sym.sympify(rhs))
#     roots = sym.solve(eq, x)
#     solution = "x = " + ", ".join(str(root).replace("I", "i") for root in roots)
#     return equation, solution

def solve_quadratic_equation(equation):
    x = sym.symbols('x')

    # Replace caret (^) with Python power operator (**)
    equation = equation.replace('^', '**')

    # Insert multiplication between number and x (e.g., 3x -> 3*x)
    equation = re.sub(r"(\d)(x)", r"\1*\2", equation)

    # Replace x followed by digits starting with 1-9 with explicit power (x2 -> x**2)
    equation = re.sub(r"(x)([1-9]\d*)", r"\1**\2", equation)

    # Now sympy can parse it safely
    lhs, rhs = equation.split('=')

    # sympify lhs and rhs expressions
    lhs_expr = sym.sympify(lhs)
    rhs_expr = sym.sympify(rhs)

    # Create sympy equation
    eq = sym.Eq(lhs_expr, rhs_expr)

    # Solve for x
    roots = sym.solve(eq, x)

    # Format roots nicely
    solution = "x = " + ", ".join(str(root).replace("I", "i") for root in roots)

    # Return fixed equation (for showing user) and solution string
    return equation, solution


def indefinite_integral(equation):
    """Compute the indefinite integral of an expression."""
    try:
        x = sym.symbols('x')
        equation = re.sub(r"(\d)(x)", r"\1*\2", equation)
        equation = re.sub(r"(x)(\d)", r"\1**\2", equation)

        equation = sym.sympify(equation)
        solution = str(sym.integrate(equation, x))

        logging.info("Indefinite integral of %s: %s + C", equation, solution)
        return solution + " + C"
    except (sym.SympifyError, ValueError, TypeError) as e:
        logging.error("Invalid equation for integration: %s", str(e))
        raise ValueError(f"Invalid equation for integration: {equation}")
    except Exception as e:
        logging.error("Error computing indefinite integral: %s", str(e))
        raise


def definite_integral(equation):
    """Compute the definite integral of an expression."""
    try:
        lower = int(equation[0])
        upper = int(equation[2])
        expr = equation[3:-2]

        x = sym.symbols('x')
        expr = re.sub(r"(\d)(x)", r"\1*\2", expr)
        expr = re.sub(r"(x)(\d)", r"\1**\2", expr)

        expr = sym.sympify(expr)
        solution = str(sym.integrate(expr, (x, lower, upper)))

        logging.info("Definite integral of %s from %s to %s: %s", expr, lower, upper, solution)
        return solution
    except (sym.SympifyError, ValueError, TypeError) as e:
        logging.error("Invalid equation for definite integration: %s", str(e))
        raise ValueError(f"Invalid equation for definite integration: {equation}")
    except Exception as e:
        logging.error("Error computing definite integral: %s", str(e))
        raise



if __name__ == '__main__':
    """Test the solver with a sample image."""
    try:
        image_path = r"/Users/your_username/Documents/equation_solver/testpics/lin3.jpg"
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Test image not found: {image_path}")

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Failed to load test image")

        show_image(image, debug=True)
        eq = extract(image)
        sol = definite_integral(eq)
        print(f"Expression: {eq}\nSolution: {sol}")
    except Exception as e:
        logging.error("Error in test: %s", str(e))




