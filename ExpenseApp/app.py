from flask import Flask, render_template, request
import expense_model

app = Flask(__name__)

# Create plot once on server start
expense_model.plot_expense()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    food = float(request.form["food"])
    rent = float(request.form["rent"])
    shopping = float(request.form["shopping"])
    transport = float(request.form["transport"])

    predicted_expense = expense_model.predict_expense(food, rent, shopping, transport)

    return render_template("index.html", predicted_expense=predicted_expense)

if __name__ == "__main__":
    app.run(debug=True)
