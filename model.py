import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

#load data

data=pd.read_csv('/path/to/your/example.csv')
X=data[['Price']]
y=data['AgeGroup'].apply(lambda x:int(x.split('-')[0]))

#train model
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)
model =LinearRegression()

#save model
with open('model.pkl','rb')as f:
          model=pickle.load(f)