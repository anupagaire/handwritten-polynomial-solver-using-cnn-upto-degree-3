import logging
import re
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtSql import QSqlDatabase, QSqlQuery

from tensorflow import keras

import segmentation
from ImageViewer import ImageLabel
from HistoryWindow import HistoryWindow
import solverO

class MainWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Polynomial Equation Solver")
        self.setMinimumSize(1280, 720)

        self.lbl_image = None
        self.txt_answer_field = None
        self.main_layout = None
        self.wgt_left_sidebar = None
        self.lyt_left_sidebar = None
        self.wgt_right_sidebar = None
        self.lyt_right_sidebar = None
        self.btn_open_image = None
        self.btn_clear_image = None
        self.btn_solve = None
        self.btn_history = None
        self.rb_expression = None
        self.rb_quadratic = None
        self.rb_cubic = None
        self.rb_linear = None
        self.rb_diff = None
        self.lbl_info = None
        self.db = None
        self.history_window = None

        self.create_widgets()
        self.create_layouts()
        self.create_connections()
        self.configure_database()

    def create_widgets(self):
        self.wgt_left_sidebar = QWidget()
        self.wgt_right_sidebar = QWidget()

        self.lbl_image = ImageLabel()
        self.lbl_image.setObjectName("ImageLabel")
        self.lbl_image.setText("Drop your image here or select it using 'Open'")
        self.lbl_image.setAlignment(Qt.AlignCenter)
        self.lbl_image.setMinimumSize(600, 400)

        self.btn_open_image = QPushButton("📂 Open")
        self.btn_clear_image = QPushButton("🧹 Clear")
        self.btn_solve = QPushButton("✅ Solve")
        self.btn_history = QPushButton("📜 History")

        self.rb_expression = QRadioButton("Expression")
        self.rb_quadratic = QRadioButton("Quadratic Equation")
        self.rb_cubic = QRadioButton("Cubic Equation")
        self.rb_linear = QRadioButton("Linear System")
        self.rb_diff = QRadioButton("Differentiation")
        self.rb_expression.setChecked(True)

        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setStyleSheet("padding: 10px; font-size: 24px;")

        self.txt_answer_field = QTextEdit()
        self.txt_answer_field.setReadOnly(True)
        self.txt_answer_field.setFixedHeight(150)

        self.history_window = HistoryWindow()
        self.display_info()

    def create_layouts(self):
        self.main_layout = QVBoxLayout()

        header = QLabel("Polynomial Equation Solver")
        header.setStyleSheet("font: bold 24px; margin: 10px 0px 5px 0px;")
        header.setAlignment(Qt.AlignCenter)

        self.lyt_left_sidebar = QVBoxLayout()
        self.lyt_left_sidebar.addWidget(self.btn_open_image)
        self.lyt_left_sidebar.addWidget(self.btn_clear_image)
        self.lyt_left_sidebar.addWidget(self.btn_solve)
        self.lyt_left_sidebar.addStretch(1)
        self.lyt_left_sidebar.addWidget(self.btn_history)
        self.wgt_left_sidebar.setLayout(self.lyt_left_sidebar)
        self.wgt_left_sidebar.setFixedWidth(160)

        equation_type_layout = QVBoxLayout()
        equation_type_layout.addWidget(self.rb_expression)
        equation_type_layout.addWidget(self.rb_quadratic)
        equation_type_layout.addWidget(self.rb_cubic)
        equation_type_layout.addWidget(self.rb_linear)
        equation_type_layout.addWidget(self.rb_diff)
        equation_type_layout.addStretch(1)

        self.lyt_right_sidebar = QVBoxLayout()
        self.lyt_right_sidebar.addLayout(equation_type_layout)
        self.lyt_right_sidebar.addWidget(self.lbl_info)
        self.lyt_right_sidebar.addStretch(1)
        self.wgt_right_sidebar.setLayout(self.lyt_right_sidebar)
        self.wgt_right_sidebar.setFixedWidth(250)

        center_layout = QHBoxLayout()
        center_layout.addWidget(self.wgt_left_sidebar)
        center_layout.addWidget(self.lbl_image, 1)
        center_layout.addWidget(self.wgt_right_sidebar)

        self.main_layout.addWidget(header)
        self.main_layout.addLayout(center_layout)
        self.main_layout.addWidget(self.txt_answer_field)

        self.setLayout(self.main_layout)

    def create_connections(self):
        self.btn_open_image.clicked.connect(self.lbl_image.browse)
        self.btn_clear_image.clicked.connect(self.clear)
        self.btn_solve.clicked.connect(self.solve_equation)
        self.btn_history.clicked.connect(self.show_history)

        for rb in [self.rb_expression, self.rb_quadratic, self.rb_cubic, self.rb_linear, self.rb_diff]:
            rb.toggled.connect(self.display_info)

    def configure_database(self):
        self.db = QSqlDatabase.addDatabase('QSQLITE')
        self.db.setDatabaseName('history.db')
        self.db.open()
        query = QSqlQuery(self.db)
        query.exec_("""CREATE TABLE IF NOT EXISTS history(equation TEXT, solution TEXT)""")

    def add_record(self, equation, solution):
        query = QSqlQuery()
        query.prepare("INSERT INTO history (equation, solution) VALUES (:equation, :solution)")
        query.bindValue(":equation", equation)
        query.bindValue(":solution", solution)
        query.exec_()
        self.history_window.load_data()

    def close_connection(self):
        self.db.close()

    def solve_equation(self):
        pixmap = self.lbl_image.pixmap()
        if pixmap:
            image = self.pixmap_to_numpy(pixmap)
            if self.rb_expression.isChecked():
                self.process_expression(image)
            elif self.rb_quadratic.isChecked():
                self.process_quadratic_eq(image)
            elif self.rb_cubic.isChecked():
                self.process_cubic_eq(image)
            elif self.rb_linear.isChecked():
                self.process_linear_system(image)
            elif self.rb_diff.isChecked():
                self.process_derivative(image)
        else:
            QMessageBox.critical(self, 'Error', 'Please input an image!')

    # Solve the expression entered as image
    def process_expression(self, image):
        try:
            expression = solverO.extract(image)
            solution = solverO.solve_expression(expression)
            self.txt_answer_field.setText(solution)
            self.add_record(expression, solution)
        except (ValueError, SyntaxError):
            QMessageBox.critical(self, 'Error', 'Invalid Expression! Please open another image!')
        except Exception as e:
            logging.exception(e)

    # Solve the quadratic equation entered as image
    def process_quadratic_eq(self, image):
        try:
            equation = solverO.extract(image)
            # equation, solution = solverO.solve_linear_equation(equation)
            equation, solution = solverO.solve_quadratic_equation(equation)

            self.add_record(equation, solution)
            solution = self.pretty(solution)
            self.txt_answer_field.setHtml(solution)
        except (ValueError, SyntaxError):
            QMessageBox.critical(self, 'Error', 'Invalid Equation! Please open another image!')
        except Exception as e:
            logging.exception(e)

    # Solve the linear equation entered as image
    def process_linear_system(self, image):
        try:
            equations = solverO.extract_linear_equations(image)
            solution = solverO.solve_linear_system(equations)
            self.txt_answer_field.setText(solution)
            self.add_record(equations, solution)
        except (ValueError, SyntaxError):
            QMessageBox.critical(self, 'Error', 'Invalid system of linear equations! Please open another image!')
        except Exception as e:
            logging.exception(e)

    # Solve the cubic equation entered as image
    def process_cubic_eq(self, image):
        try:
            equation = solverO.extract(image)
            equation,solution = solverO.solve_cubic_equation(equation)
            # equation, solution = solverO.solve_quadratic_equation(equation)

            self.txt_answer_field.setHtml(self.pretty(solution))
            self.add_record(equation, solution)
        except (ValueError, SyntaxError):
            QMessageBox.critical(self, 'Error', 'Invalid Cubic Equation!')
        except Exception as e:
            logging.exception(e)

    # Solve the differentiation equation entered as image
    def process_derivative(self, image):
        try:
            equation = solverO.extract(image)
            solution = solverO.differentiate(equation)
            equation = re.sub(r"(\d)(x)", r"\1*\2", equation)
            equation = re.sub(r"(x)(\d)", r"\1**\2", equation)
            self.add_record(equation, "Derivative: " + solution)
            solution = self.pretty(solution)
            solution = solution.replace("*", "")
            self.txt_answer_field.setHtml(solution)
        except (ValueError, SyntaxError):
            QMessageBox.critical(self, 'Error', 'Could not differentiate the equation! Please open another image!')
        except Exception as e:
            logging.exception(e)

    def show_history(self):
        self.history_window.exec_()

    def clear(self):
        self.lbl_image.setPixmap(QPixmap())

    def display_info(self):
        if self.rb_expression.isChecked():
            self.lbl_info.setText("Solves expressions like 1+7, 5x5 etc.\nDivision not supported.")
        elif self.rb_quadratic.isChecked():
            self.lbl_info.setText("Solves quadratic equations like 5x^2 + 1 = 0.\nSupports variable x only.")
        elif self.rb_cubic.isChecked():
            self.lbl_info.setText("Solves cubic equations like 3x^3 + 2x^2 + 8x = 7.\nSupports variable x only.")
        elif self.rb_linear.isChecked():
            self.lbl_info.setText("Solves a system of equations like:\nx + 2y = 5\n2x + 3y = 7")
        elif self.rb_diff.isChecked():
            self.lbl_info.setText("Finds the derivative of expressions like 3x^2\nDerivatives are with respect to x only")

    @staticmethod
    def pixmap_to_numpy(pixmap):
        image = pixmap.toImage()
        image = image.convertToFormat(QImage.Format_RGBA8888)
        width, height = image.width(), image.height()
        ptr = image.bits()
        ptr.setsize(image.byteCount())
        image = np.array(ptr).reshape((height, width, 4))
        return image

    @staticmethod
    def pretty(text):
        text = text.replace("\n", "<br>")
        text = re.sub(r"sqrt\(([^)]+)\)", r"&radic;\1", text)
        text = re.sub(r"\*\*(\d)", r"<sup>\1</sup>", text)
        return text

def main():
    app = QApplication([])  # QApplication specializes QGuiApplication with some functionality needed for QWidget
    app.setStyle("Fusion")
    with open("style.css", 'r') as style:
        app.setStyleSheet(style.read())

    window = MainWindow()
    app.aboutToQuit.connect(window.close_connection)
    window.show()
    app.exec_()

if __name__ == "__main__":
    main()

