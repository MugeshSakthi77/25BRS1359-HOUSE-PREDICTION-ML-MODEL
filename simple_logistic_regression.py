import pandas as pd
# sklearn is the most used python machine-learning library
from sklearn.linear_model import LogisticRegression #from the sklearn.linear_model Logistic Regression package has been taken
from sklearn.model_selection import train_test_split # used to split training and test data
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report #accuracy score->used to calculate accuracy
# confusion_matrix,classification_report -> used to analyze some even complex statistical reports

data = {"student marks:":[11,24,32,54,23,76,48,78],"Result:":[0,0,0,1,0,1,0,1]}
df = pd.DataFrame(data)
print(df)

X = df[["student marks:"]]
y = df[["Result:"]]

model = LogisticRegression() # makes more like a empty model capable of doing logistic regression
model.fit(X,y) # matching X input values with Y

pred_input = int(input("Enter your marks: "))
pred_output = model.predict([[pred_input]]) # the model always expects a 2d array that is why here [[]] brackets are used
print(pred_output)

print(accuracy_score(y,model.predict(X))) # used to calculate accuracy

print(classification_report(y,model.predict(X))) # used to do a classification report


#F1 SCORE -> HAS TO BE THE THRESHOLD SCORE (STANDARD 0.5 FOR LOGISTIC REGRESSION)
# more threshold -> mostly negative
# less threshold-> mostly positive
