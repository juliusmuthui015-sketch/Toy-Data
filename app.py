from flask import Flask,request,jsonify
import pickle
import pandas as pd

app=Flask(__name__)

#load model
with open('model.pkl','rb') as f:
    model=pickle.load

    @app.route('/predict',methods=['POST'])
    def predict():
        data=request.get_json()
        price =data['price']
        prediction=model.predict([[price]])
        return jsonify({'age_group':str(prediction[0])})
    
    if __name__=='__main__':
        app.run(debug=True)