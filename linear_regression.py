#ML LIFECYCLE
#DATA COLLECTION
#INDEPENDENT AND DEPENDENT VAR
#TRAIN TEST SPLIT
#MODEL GENERALISATION
#MODEL PREDICTION
#MODEL EVALUATION

#LINEAR REGRESSION
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression # for linear regression model
from sklearn.model_selection import train_test_split # for splitting the values for testing and splitting
from sklearn.metrics import r2_score, mean_squared_error # to find the error values and accuracy

data={"placement_score":[2,3,4,4.6,2.8,7.2,8.1,9,10,1.2],"Package":[1.5,2.6,4,4.5,2,7,7.5,8,9,0]} # these values are for sample don't care about the
# about the accuracy and error percentage
df=pd.DataFrame(data)
print(df)

X=df[["placement_score"]] #ind var -> must always be in form of 2-d array
y=df["Package"] #dep var -> must be in form a 1-d array as only one dep variable is present

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2) # splits 20 percent randomly for testing

model=LinearRegression() # making the model variable based off linear regression
model.fit(X_train,y_train) # MASTER LINE TO TRAIN THE MODEL
 
pred_value=model.predict(X_test) # the test data will be in the form of array, y values for this test data will be displayed
print(pred_value)

print(r2_score(y_test,pred_value)) # the predicted values of y is compared with the actual y_test value and accuracy is calculated
print(mean_squared_error(y_test,pred_value)) # the error percentage is calculated

new_input=int(input("enter placement score")) 
pred=model.predict([[new_input]]) # giving the independent variable in form of 2-d array
print(pred)