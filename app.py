from flask import Flask, request, render_template
import numpy as np
import pickle

# Load your trained model
model = pickle.load(open("model.pkl", "rb"))

app = Flask(__name__)

@app.route('/')
def index():
    return render_template("index.html")


@app.route("/prediction", methods=['POST'])
def predict():
    features = request.form['Check']
    features_lst = features.strip().split(',')

    # Check how many inputs
    print("Number of features entered:", len(features_lst))

    np_features = np.asarray(features_lst, dtype=np.float32)

    # Check shape
    print("Input shape:", np_features.shape)

    np_features_reshaped = np_features.reshape(1, -1)

    pred = model.predict(np_features_reshaped)

    print("Model prediction:", pred)
    print("Type of first element:", type(pred[0]))

    if pred[0] == "M":
        output = ["Mine's"]
    elif pred[0] == "R":
        output = ["Rock's"]
    else:
        output = ["Unknown"]

    return render_template('index.html', message=output)


#python main
if __name__ == "__main__":
    app.run(debug=True)