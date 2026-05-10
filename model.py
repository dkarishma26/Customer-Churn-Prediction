import pandas as pd                       
import matplotlib.pyplot as plt            
import warnings                              
warnings.filterwarnings('ignore')            

from sklearn.preprocessing import LabelEncoder, StandardScaler   
from sklearn.pipeline import Pipeline                            
from sklearn.model_selection import train_test_split             
from sklearn.metrics import accuracy_score, classification_report  
from sklearn.linear_model import LogisticRegression             
import joblib                               

# LOAD THE DATASET
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"  

data = pd.read_csv(DATA_PATH)              
print("Dataset shape:", data.shape)        
print(data.head())                          


# EXPLORE THE DATA

print("\nNull values:\n", data.isna().sum())         
print("\nChurn distribution:\n", data['Churn'].value_counts()) 


# CLEAN THE DATA

data = data.drop(columns=['customerID'])    

data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')   
data['TotalCharges'].fillna(data['TotalCharges'].median(), inplace=True)    


# DETECT AND REMOVE OUTLIERS

plt.figure(figsize=(12, 4))                 
plt.subplot(1, 3, 1)                        
plt.boxplot(data['tenure'])                 
plt.title('Tenure')                         

plt.subplot(1, 3, 2)                        
plt.boxplot(data['MonthlyCharges'])         
plt.title('Monthly Charges')              

plt.subplot(1, 3, 3)                       
plt.boxplot(data['TotalCharges'])           
plt.title('Total Charges')                 

plt.tight_layout()                          
plt.savefig("outlier_boxplots.png")         
plt.close()                                
print("Saved outlier_boxplots.png")         

data = data[(data['tenure'] >= 0) & (data['tenure'] <= 72)]  


#  LABEL ENCODING (convert text to numbers)

encoder = LabelEncoder()                

categorical_cols = [                        
    'gender',                               
    'Partner',                              
    'Dependents',                           
    'PhoneService',                         
    'MultipleLines',                        
    'InternetService',                      
    'OnlineSecurity',                      
    'OnlineBackup',                         
    'DeviceProtection',                    
    'TechSupport',                         
    'StreamingTV',                      
    'StreamingMovies',                     
    'Contract',                          
    'PaperlessBilling',                     
    'PaymentMethod',                       
    'Churn'                               
]

for col in categorical_cols:               
    data[col] = encoder.fit_transform(data[col])  

print("\nData after encoding:\n", data.head())  


# SPLIT INTO FEATURES AND TARGET


X = data.drop(columns=['Churn'])            
y = data['Churn']                           

joblib.dump(list(X.columns), "feature_names.pkl")  

X_train, X_test, y_train, y_test = train_test_split(
    X, y,                                   
    test_size=0.2,                          
    random_state=42                     
)

# TRAIN LOGISTIC REGRESSION MODEL

model = Pipeline([                          
    ('scaler', StandardScaler()),          
    ('model', LogisticRegression(max_iter=1000))  
])

model.fit(X_train, y_train)                
y_pred = model.predict(X_test)             

acc = accuracy_score(y_test, y_pred)       
print(f"\nLogistic Regression Accuracy: {acc:.4f}")  
print(classification_report(y_test, y_pred))        


# SAVE THE TRAINED MODEL

joblib.dump(model, "best_model.pkl")       
print("\n✅ Model saved as best_model.pkl") 