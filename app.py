import streamlit as st                           
import streamlit.components.v1 as components       
import pandas as pd                              
import numpy as np                             
import joblib                                    
import os                                       
import matplotlib.pyplot as plt                  
import seaborn as sns                            
from sklearn.preprocessing import LabelEncoder, StandardScaler  
from sklearn.linear_model import LogisticRegression              
from sklearn.pipeline import Pipeline                           
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Customer Churn Prediction",     
    page_icon="📉",                               
    layout="wide"                               
)

st.title("📉 Customer Churn Prediction")                                 
st.markdown("Predict whether a customer is likely to **churn** (leave) or **stay**.")  
st.markdown("---")                                                         


# SAMPLE DATA — 20 hardcoded demo customers

SAMPLE_DATA = pd.DataFrame([                   
    ["Female",0,"Yes","No",1, "No","No phone service","DSL","No","Yes","No","No","No","No","Month-to-month","Yes","Electronic check",29.85,29.85,"Yes"],    
    ["Male",  0,"No", "No",34,"Yes","No",             "DSL","Yes","No","Yes","No","No","No","One year",      "No", "Mailed check",    56.95,1889.5,"No"],   
    ["Male",  0,"No", "No",2, "Yes","No",             "DSL","Yes","Yes","No","No","No","No","Month-to-month","Yes","Mailed check",    53.85,108.15,"Yes"],   
    ["Male",  0,"No", "No",45,"No","No phone service","DSL","Yes","No","Yes","Yes","No","No","One year","No","Bank transfer (automatic)",42.30,1840.75,"No"],
    ["Female",0,"No", "No",2, "Yes","No",             "Fiber optic","No","No","No","No","No","No","Month-to-month","Yes","Electronic check",70.70,151.65,"Yes"],  
    ["Female",0,"Yes","No",8, "Yes","Yes",            "Fiber optic","No","No","No","No","Yes","Yes","Month-to-month","Yes","Electronic check",99.65,820.5,"Yes"],  
    ["Male",  0,"No","Yes",22,"Yes","Yes",            "Fiber optic","No","No","No","No","Yes","No","Month-to-month","Yes","Electronic check",89.10,1949.4,"Yes"],  
    ["Female",0,"No", "No",10,"No","No phone service","DSL","Yes","No","No","Yes","No","No","Month-to-month","No","Electronic check",29.75,301.9,"No"],          
    ["Female",0,"Yes","No",28,"Yes","Yes",            "Fiber optic","No","No","No","No","Yes","No","Month-to-month","Yes","Electronic check",104.8,3046.05,"Yes"],
    ["Male",  0,"No", "No",62,"Yes","Yes",            "Fiber optic","No","Yes","Yes","No","Yes","Yes","One year","Yes","Credit card (automatic)",106.25,6658.0,"No"],  
    ["Male",  0,"No", "No",13,"Yes","No","No","No internet service","No internet service","No internet service","No internet service","No internet service","No internet service","Month-to-month","No","Mailed check",19.7,256.35,"No"],   
    ["Male",  0,"No", "No",16,"Yes","No","No","No internet service","No internet service","No internet service","No internet service","No internet service","No internet service","Two year","No","Mailed check",19.65,309.6,"No"],      
    ["Male",  0,"No", "No",58,"Yes","Yes",            "Fiber optic","No","Yes","No","No","Yes","Yes","One year","Yes","Credit card (automatic)",100.35,5765.7,"No"],  
    ["Female",0,"Yes","Yes",49,"Yes","No",            "DSL","Yes","Yes","Yes","No","No","Yes","Two year","No","Bank transfer (automatic)",51.65,2512.6,"No"],         
    ["Male",  0,"No", "No",25,"Yes","No",             "DSL","No","No","No","No","No","No","Month-to-month","Yes","Electronic check",45.25,1163.1,"No"],              
    ["Female",0,"No", "No",69,"Yes","Yes",            "Fiber optic","Yes","Yes","No","No","Yes","Yes","Two year","No","Credit card (automatic)",103.7,7183.6,"No"],  
    ["Male",  0,"Yes","No",52,"Yes","Yes",            "Fiber optic","No","No","Yes","Yes","No","No","Month-to-month","Yes","Electronic check",90.85,4691.75,"Yes"],  
    ["Female",0,"No", "No",71,"Yes","No",             "DSL","Yes","Yes","No","Yes","No","No","Two year","No","Bank transfer (automatic)",50.15,3567.6,"No"],         
    ["Male",  1,"No", "No",1, "Yes","No",             "Fiber optic","No","No","No","No","No","No","Month-to-month","Yes","Electronic check",69.65,69.65,"Yes"],      
    ["Female",0,"Yes","No",72,"Yes","Yes",            "Fiber optic","Yes","Yes","Yes","Yes","Yes","Yes","Two year","Yes","Credit card (automatic)",114.85,8039.1,"No"],  
], columns=[                                    
    "gender","SeniorCitizen","Partner","Dependents","tenure","PhoneService",
    "MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
    "DeviceProtection","TechSupport","StreamingTV","StreamingMovies",
    "Contract","PaperlessBilling","PaymentMethod","MonthlyCharges","TotalCharges","Churn"
])


# PREPROCESSING FUNCTION

def preprocess(df: pd.DataFrame, drop_churn=True) -> pd.DataFrame:  
    df = df.copy()                               

    if 'customerID' in df.columns:              
        df = df.drop(columns=['customerID'])     

    if drop_churn and 'Churn' in df.columns:   
        df = df.drop(columns=['Churn'])          

    if 'TotalCharges' in df.columns:            
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)    

    categorical_cols = [                         
        'gender','Partner','Dependents','PhoneService','MultipleLines',
        'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection',
        'TechSupport','StreamingTV','StreamingMovies','Contract',
        'PaperlessBilling','PaymentMethod'
    ]

    enc = LabelEncoder()                         
    for col in categorical_cols:                 
        if col in df.columns:                    
            df[col] = enc.fit_transform(df[col].astype(str))  

    return df                                    

# LOAD OR TRAIN MODEL

@st.cache_resource                               
def get_model():                                 
    if os.path.exists("best_model.pkl"):         
        return joblib.load("best_model.pkl"), "loaded"  

    df = SAMPLE_DATA.copy()                     

    enc = LabelEncoder()                        
    cat = ['gender','Partner','Dependents','PhoneService','MultipleLines',
           'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection',
           'TechSupport','StreamingTV','StreamingMovies','Contract',
           'PaperlessBilling','PaymentMethod','Churn']  

    for col in cat:                             
        df[col] = enc.fit_transform(df[col].astype(str))  

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')  
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)     

    X = df.drop(columns=['Churn'])           
    y = df['Churn']                              

    pipe = Pipeline([                            
        ('scaler', StandardScaler()),            
        ('model', LogisticRegression(max_iter=1000))  
    ])
    pipe.fit(X, y)                            
    return pipe, "demo"                         

model, model_source = get_model()              

# SESSION STATE — remembers user's mode choice

if "mode" not in st.session_state:             
    st.session_state.mode = None                

if "working_df" not in st.session_state:       
    st.session_state.working_df = None         

if "prediction_done" not in st.session_state:   
    st.session_state.prediction_done = False    

# MODE CHOOSER — two big buttons at the top

st.subheader("Choose How to Get Started")      
col_a, col_b = st.columns(2)                    

with col_a:                                      
    st.markdown("### 🎯 Demo Mode")              
    st.markdown("Use our built-in sample dataset — no file needed. Great for exploring the app.")  
    if st.button("▶ Try Sample Data", use_container_width=True):  
        st.session_state.mode = "demo"           
        st.session_state.working_df = SAMPLE_DATA.copy()  

with col_b:                                      
    st.markdown("### 📂 Upload Mode")            
    st.markdown("Upload your own Telco Churn CSV and run predictions on real data.")  
    if st.button("⬆ Upload Your Dataset", use_container_width=True):  
        st.session_state.mode = "upload"         
        st.session_state.working_df = None       

st.markdown("---")                               

# UPLOAD FILE WIDGET (shown only in upload mode)

if st.session_state.mode == "upload":            
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])  
    if uploaded_file:                            
        st.session_state.working_df = pd.read_csv(uploaded_file)  
        st.success(f"File uploaded! {len(st.session_state.working_df)} rows loaded.")  

if st.session_state.working_df is None:          
    st.info("👆 Please choose a mode above to get started.")  

else:

    df_raw = st.session_state.working_df.copy()      

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Dashboard",
        "📈 Visualizations",
        "🔮 Predictions",
        "📝 Conclusion"
    ])

    # TAB 1 — DASHBOARD (Customer Overview + Churn Distribution)

    with tab1:
        st.header("📊 Customer Dashboard")          

        total_customers   = len(df_raw)              
        churn_col_exists  = 'Churn' in df_raw.columns  

        if churn_col_exists:                         
            churn_yes = df_raw['Churn'].isin(['Yes', 1, '1']).sum()  
            churn_rate = round((churn_yes / total_customers) * 100, 1)  
        avg_monthly = round(df_raw['MonthlyCharges'].mean(), 2)  
        avg_tenure  = round(df_raw['tenure'].mean(), 1)          

        m1, m2, m3, m4 = st.columns(4)              
        m1.metric("👥 Total Customers", total_customers)          
        if churn_col_exists:                         
            m2.metric("🔴 Churned Customers", int(churn_yes))     
            m3.metric("📉 Churn Rate", f"{churn_rate}%")          
        m4.metric("💰 Avg Monthly Charges", f"₹{avg_monthly}")    

        st.markdown("---")                           

        st.subheader("Churn Distribution")        

        if churn_col_exists:                         
            churn_counts = df_raw['Churn'].value_counts()  

            fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))  

            ax1.bar(                                 
                churn_counts.index,                  
                churn_counts.values,                 
                color=['#1B6CA8', '#E8543A']          
            )
            ax1.set_title("Churn Count (Bar Chart)", fontsize=13)  
            ax1.set_xlabel("Churn")                  
            ax1.set_ylabel("Number of Customers")    
            ax1.set_ylim(0, max(churn_counts.values) * 1.18)  
            for i, v in enumerate(churn_counts.values):  
                ax1.text(i, v + max(churn_counts.values) * 0.03, str(v), ha='center', fontweight='bold', fontsize=11)  

            ax2.pie(                                 
                churn_counts.values,                 
                labels=churn_counts.index,           
                autopct='%1.1f%%',                   
                colors=['#1B6CA8', '#E8543A'],         
                startangle=90                        
            )
            ax2.set_title("Churn Distribution (Pie Chart)", fontsize=13)  

            plt.tight_layout()                       
            st.pyplot(fig1)                          
            plt.close(fig1)                          

            st.info(f"💡 **Insight:** {churn_rate}% of customers churned. "
                    f"This means the dataset is imbalanced — there are more loyal customers than churners. "
                    f"The model needs to handle this imbalance carefully.")  
        else:
            st.warning("Churn column not found in dataset. Upload a dataset with a 'Churn' column to see this chart.")  

    
    # TAB 2 — VISUALIZATIONS (All Analysis Charts)

    with tab2:
        st.header("📈 Data Visualizations")          

        if not churn_col_exists:                     
            st.warning("Visualizations require a 'Churn' column in the dataset.")  
            st.stop()                                

        df_encoded = preprocess(df_raw.copy(), drop_churn=False)  
        df_encoded['Churn'] = LabelEncoder().fit_transform(df_encoded['Churn'].astype(str))  

        st.markdown("---")                           

        st.subheader("Feature vs Churn Analysis")  

        col1, col2 = st.columns(2)                   

        with col1:
            fig2, ax = plt.subplots(figsize=(6, 4))  
            contract_churn = df_raw.groupby(['Contract', 'Churn']).size().unstack(fill_value=0)  
            contract_churn.plot(kind='bar', ax=ax, color=['#1B6CA8', '#E8543A'], edgecolor='white')  
            ax.set_title("Contract Type vs Churn", fontsize=13)  
            ax.set_xlabel("Contract Type")           
            ax.set_ylabel("Number of Customers")     
            ax.legend(title="Churn")                 
            ax.tick_params(axis='x', rotation=15)    
            plt.tight_layout()                       
            st.pyplot(fig2)                          
            plt.close(fig2)                          
            st.info("💡 **Insight:** Month-to-month customers churn much more than those on longer contracts.")  

        with col2:
            fig3, ax = plt.subplots(figsize=(6, 4))  
            churn_groups = [                         
                df_raw[df_raw['Churn'] == label]['MonthlyCharges'].values  
                for label in df_raw['Churn'].unique()  
            ]
            ax.boxplot(churn_groups, labels=df_raw['Churn'].unique(), patch_artist=True,  
                       boxprops=dict(facecolor='#45B29D', alpha=0.85))  
            ax.set_title("Monthly Charges vs Churn", fontsize=13)  
            ax.set_xlabel("Churn")                   
            ax.set_ylabel("Monthly Charges ($)")     
            plt.tight_layout()                       
            st.pyplot(fig3)                          
            plt.close(fig3)                          
            st.info("💡 **Insight:** Customers who churn tend to have higher monthly charges.")  

        fig4, ax = plt.subplots(figsize=(10, 4))    
        for label, color in zip(df_raw['Churn'].unique(), ['#1B6CA8', '#E8543A']):  
            subset = df_raw[df_raw['Churn'] == label]['tenure']  
            ax.hist(subset, bins=15, alpha=0.6, label=f'Churn={label}', color=color, edgecolor='black')  
        ax.set_title("Tenure Distribution vs Churn", fontsize=13)  
        ax.set_xlabel("Tenure (Months)")             
        ax.set_ylabel("Number of Customers")         
        ax.legend()                                  
        plt.tight_layout()                           
        st.pyplot(fig4)                              
        plt.close(fig4)                              
        st.info("💡 **Insight:** Customers with very low tenure (0–10 months) churn the most. Long-term customers (50+ months) are very loyal.")  

        st.markdown("---")                           

        st.subheader("Correlation Heatmap")   

        fig5, ax = plt.subplots(figsize=(12, 7))    
        corr_matrix = df_encoded.corr()             
        sns.heatmap(                                 
            corr_matrix,                             
            annot=True,                              
            fmt=".1f",                               
            cmap="coolwarm",                         
            linewidths=0.5,                          
            ax=ax                                    
        )
        ax.set_title("Feature Correlation Heatmap", fontsize=14)  
        plt.tight_layout()                           
        st.pyplot(fig5)                              
        plt.close(fig5)                              
        st.info("💡 **Insight:** Tenure has a strong negative correlation with Churn — the longer a customer stays, the less likely they are to leave. "
                "MonthlyCharges has a positive correlation — higher bills increase churn risk.")  

        st.markdown("---")                           

        st.subheader("Model Performance")         

        X_eval = df_encoded.drop(columns=['Churn'])  
        y_eval = df_encoded['Churn']                 
        y_pred_eval = model.predict(X_eval)          

        col3, col4 = st.columns(2)                   

        with col3:
            fig6, ax = plt.subplots(figsize=(5, 4))  
            cm = confusion_matrix(y_eval, y_pred_eval)  
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stay", "Churn"])  
            disp.plot(ax=ax, colorbar=False, cmap='Blues')  
            ax.set_title("Confusion Matrix", fontsize=13)   
            plt.tight_layout()                       
            st.pyplot(fig6)                          
            plt.close(fig6)                          
            st.info("💡 **How to read:** Top-left = correctly predicted Stay. "
                    "Bottom-right = correctly predicted Churn. "
                    "Top-right = wrongly predicted Churn (False Positive). "
                    "Bottom-left = missed actual Churn (False Negative).")  

        with col4:
            from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score  

            accuracy  = accuracy_score(y_eval, y_pred_eval)                         
            precision = precision_score(y_eval, y_pred_eval, zero_division=0)       
            recall    = recall_score(y_eval, y_pred_eval, zero_division=0)          
            f1        = f1_score(y_eval, y_pred_eval, zero_division=0)              

            metrics_names  = ['Accuracy', 'Precision', 'Recall', 'F1-Score']        
            metrics_values = [accuracy, precision, recall, f1]                      

            fig7, ax = plt.subplots(figsize=(5, 4))  
            bars = ax.bar(metrics_names, metrics_values, color=['#1B6CA8','#45B29D','#E8543A','#F5A623'], edgecolor='white')  
            ax.set_ylim(0, 1.1)                      
            ax.set_title("Model Evaluation Metrics", fontsize=13)  
            ax.set_ylabel("Score (0 to 1)")          
            for bar, val in zip(bars, metrics_values):  
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,  
                        f'{val:.2f}', ha='center', fontweight='bold')  
            plt.tight_layout()                       
            st.pyplot(fig7)                          
            plt.close(fig7)                          
            st.info(f"💡 **Results:** Accuracy={accuracy:.2f}, Precision={precision:.2f}, "
                    f"Recall={recall:.2f}, F1={f1:.2f}")  

        st.markdown("---")                           

        st.subheader("Feature Importance")     

        feature_names = X_eval.columns.tolist()      
        coefficients  = model.named_steps['model'].coef_[0]  
        importance_df = pd.DataFrame({               
            'Feature':     feature_names,            
            'Importance':  np.abs(coefficients)      
        }).sort_values('Importance', ascending=False).head(10)  

        fig8, ax = plt.subplots(figsize=(10, 5))    
        ax.barh(                                     
            importance_df['Feature'],                
            importance_df['Importance'],             
            color='#45B29D',                          
            edgecolor='black'                        
        )
        ax.set_title("Top 10 Most Important Features (Logistic Regression Coefficients)", fontsize=13)  
        ax.set_xlabel("Importance Score (|Coefficient|)")  
        ax.invert_yaxis()                            
        plt.tight_layout()                           
        st.pyplot(fig8)                              
        plt.close(fig8)                              
        st.info("💡 **Insight:** Features with higher scores have more influence on the prediction. "
                "These are the key drivers of customer churn in the dataset.")  

        st.markdown("---")                           

        st.subheader("Churn Risk Segmentation")   

        probas_all = model.predict_proba(X_eval)[:, 1]  

        def risk_label(prob):                        
            if prob >= 0.7:                          
                return 'High Risk'
            elif prob >= 0.4:                        
                return 'Medium Risk'
            else:                                    
                return 'Low Risk'

        risk_labels  = [risk_label(p) for p in probas_all]   
        risk_counts  = pd.Series(risk_labels).value_counts()  

        col5, col6 = st.columns(2)                   

        with col5:
            fig9, ax = plt.subplots(figsize=(5, 4))  
            ax.bar(                                  
                risk_counts.index,                   
                risk_counts.values,                  
                color=['#E8543A','#F5A623','#45B29D'],  
                edgecolor='white'
            )
            ax.set_title("Customer Risk Segmentation", fontsize=13)  
            ax.set_xlabel("Risk Category")           
            ax.set_ylabel("Number of Customers")     
            ax.set_ylim(0, max(risk_counts.values) * 1.18)  
            for i, v in enumerate(risk_counts.values):  
                ax.text(i, v + max(risk_counts.values) * 0.03, str(v), ha='center', fontweight='bold', fontsize=11)  
            plt.tight_layout()
            st.pyplot(fig9)
            plt.close(fig9)

        with col6:
            fig10, ax = plt.subplots(figsize=(5, 4))  
            ax.pie(
                risk_counts.values,                  
                labels=risk_counts.index,            
                autopct='%1.1f%%',                   
                colors=['#E8543A','#F5A623','#45B29D'],   
                startangle=90                        
            )
            ax.set_title("Risk Distribution (Pie)", fontsize=13)  
            plt.tight_layout()
            st.pyplot(fig10)
            plt.close(fig10)

        st.info("💡 **Insight:** High Risk customers need immediate attention — offer them discounts or upgrade their plan. "
                "Medium Risk customers need engagement. Low Risk customers are loyal.")  

    # TAB 3 — PREDICTIONS

    with tab3:
        st.header("🔮 Run Predictions")              

        st.subheader("Data Preview")                 
        st.dataframe(df_raw.head(10), use_container_width=True)  
        st.info(f"Total rows: {len(df_raw)}")        

        st.markdown("---")                           

        if st.button("🚀 Predict Churn for All Customers", use_container_width=True):  
            try:                                     
                processed_df = preprocess(df_raw.copy(), drop_churn=True)  
                preds  = model.predict(processed_df)           
                probas = model.predict_proba(processed_df)     

                result_df = df_raw.copy()                      
                if 'Churn' in result_df.columns:               
                    result_df = result_df.drop(columns=['Churn'])  
                result_df['Prediction']   = pd.Series(preds).map({1: '🔴 Churn', 0: '🟢 Stay'}).values  
                result_df['Churn_Prob_%'] = (probas[:, 1] * 100).round(1)  

                st.subheader("✅ Prediction Results")           
                st.dataframe(result_df.head(30), use_container_width=True)  

                churn_pred = (preds == 1).sum()                
                stay_pred  = (preds == 0).sum()                
                m1, m2, m3 = st.columns(3)                     
                m1.metric("Total Customers",   len(preds))     
                m2.metric("Predicted Churn",   int(churn_pred))  
                m3.metric("Predicted Stay",    int(stay_pred))   

                # Build Conclusion Summary from prediction results

                total_pred      = len(preds)                                         
                churn_count_pred = int((preds == 1).sum())                           
                stay_count_pred  = int((preds == 0).sum())                           
                churn_rate_pred  = round((churn_count_pred / total_pred) * 100, 1)  
                avg_churn_prob   = round(probas[:, 1].mean() * 100, 1)              

                high_risk   = int((probas[:, 1] >= 0.7).sum())   
                medium_risk = int(((probas[:, 1] >= 0.4) & (probas[:, 1] < 0.7)).sum())  
                low_risk    = int((probas[:, 1] < 0.4).sum())    

                if 'MonthlyCharges' in result_df.columns:        
                    avg_charge_churn = round(result_df[result_df['Prediction'] == '🔴 Churn']['MonthlyCharges'].mean(), 2)  
                    avg_charge_stay  = round(result_df[result_df['Prediction'] == '🟢 Stay']['MonthlyCharges'].mean(), 2)   
                else:
                    avg_charge_churn = avg_charge_stay = "N/A"   

                conclusion_lines = [
                    "=" * 60,
                    "  CHURN PREDICTION CONCLUSION REPORT",
                    "=" * 60,
                    f"Total Customers Analyzed   : {total_pred}",
                    f"Predicted to Churn         : {churn_count_pred} ({churn_rate_pred}%)",
                    f"Predicted to Stay          : {stay_count_pred} ({round(100 - churn_rate_pred, 1)}%)",
                    f"Average Churn Probability  : {avg_churn_prob}%",
                    "-" * 60,
                    "RISK SEGMENTATION",
                    f"  High Risk  (>=70% churn prob) : {high_risk} customers",
                    f"  Medium Risk (40-69%)          : {medium_risk} customers",
                    f"  Low Risk   (<40%)             : {low_risk} customers",
                    "-" * 60,
                    "AVERAGE MONTHLY CHARGES",
                    f"  Churners : ₹{avg_charge_churn}",
                    f"  Stayers  : ₹{avg_charge_stay}",
                    "-" * 60,
                    "KEY INSIGHTS",
                    f"  1. {churn_rate_pred}% of customers are at risk of churning.",
                    f"  2. {high_risk} customers are HIGH RISK and need immediate retention action.",
                    f"  3. Churners pay on average ₹{avg_charge_churn}/month — higher bills drive churn.",
                    f"  4. {low_risk} customers are loyal and LOW RISK.",
                    "-" * 60,
                    "RECOMMENDATIONS",
                    "  - Contact High Risk customers with special discount offers immediately.",
                    "  - Encourage monthly contract customers to switch to annual plans.",
                    "  - Review pricing for customers with MonthlyCharges above ₹65.",
                    "  - Focus onboarding support on new customers (tenure < 6 months).",
                    "=" * 60,
                ]

                # Save results to session_state so Tab 4 can read them

                st.session_state.prediction_done      = True            
                st.session_state.result_df            = result_df       
                st.session_state.conclusion_lines     = conclusion_lines  
                st.session_state.total_pred           = total_pred
                st.session_state.churn_count_pred     = churn_count_pred
                st.session_state.stay_count_pred      = stay_count_pred
                st.session_state.churn_rate_pred      = churn_rate_pred
                st.session_state.avg_churn_prob       = avg_churn_prob
                st.session_state.high_risk            = high_risk
                st.session_state.medium_risk          = medium_risk
                st.session_state.low_risk             = low_risk
                st.session_state.avg_charge_churn     = avg_charge_churn
                st.session_state.avg_charge_stay      = avg_charge_stay

                dl1, dl2 = st.columns(2)                               

                with dl1:
                    csv_clean = result_df.copy()                               
                    csv_clean['Prediction'] = csv_clean['Prediction'].replace({'🔴 Churn': 'Churn', '🟢 Stay': 'Stay'})  
                    csv_preds = csv_clean.to_csv(index=False).encode('utf-8') 
                    st.download_button(
                        "⬇️ Download Predictions CSV",                 
                        data=csv_preds,                                
                        file_name="churn_predictions.csv",             
                        mime="text/csv",                               
                        use_container_width=True,                      
                        key="dl_preds_tab3"                            
                    )

                with dl2:
                    blank_row  = pd.DataFrame([[""] * len(csv_clean.columns)], columns=csv_clean.columns)  
                    conc_block = pd.DataFrame(                         
                        [[""] * len(csv_clean.columns)] * len(conclusion_lines),  
                        columns=csv_clean.columns                      
                    )
                    conc_block.iloc[:, 0] = conclusion_lines           

                    combined_df = pd.concat([csv_clean, blank_row, conc_block], ignore_index=True)  
                    csv_combined = combined_df.to_csv(index=False).encode('utf-8')  

                    st.download_button(
                        "⬇️ Download Predictions + Conclusion CSV",    
                        data=csv_combined,                             
                        file_name="churn_predictions_with_conclusion.csv",  
                        mime="text/csv",                               
                        use_container_width=True,                      
                        key="dl_combined_tab3"                         
                    )

                st.info("✅ Predictions complete! Go to the **📝 Conclusion** tab to see the full prediction conclusion report.")

            except Exception as e:                             
                st.error(f"Error during prediction: {e}")      
                st.write("Make sure the CSV columns match the required format.")  

    # TAB 4 — PREDICTION CONCLUSION

    with tab4:
        st.header("📝 Prediction Conclusion")        

        if not st.session_state.get("prediction_done", False):  
            st.info("🔮 Run predictions first in the **Predictions** tab to see the conclusion here.")  
            st.stop()                                

        result_df        = st.session_state.result_df           
        conclusion_lines = st.session_state.conclusion_lines    
        total_pred       = st.session_state.total_pred          
        churn_count_pred = st.session_state.churn_count_pred    
        stay_count_pred  = st.session_state.stay_count_pred     
        churn_rate_pred  = st.session_state.churn_rate_pred     
        avg_churn_prob   = st.session_state.avg_churn_prob      
        high_risk        = st.session_state.high_risk           
        medium_risk      = st.session_state.medium_risk         
        low_risk         = st.session_state.low_risk            
        avg_charge_churn = st.session_state.avg_charge_churn    
        avg_charge_stay  = st.session_state.avg_charge_stay     

        st.subheader("📊 Prediction Summary")        

        m1, m2, m3, m4 = st.columns(4)              
        m1.metric("👥 Total Customers",  total_pred)                         
        m2.metric("🔴 Predicted Churn",  f"{churn_count_pred} ({churn_rate_pred}%)")  
        m3.metric("🟢 Predicted Stay",   f"{stay_count_pred} ({round(100-churn_rate_pred,1)}%)")  
        m4.metric("📉 Avg Churn Prob",   f"{avg_churn_prob}%")               

        st.markdown("---")                           

        st.subheader("⚠️ Customer Risk Segmentation Result")  

        r1, r2, r3 = st.columns(3)                  
        r1.metric("🔴 High Risk Customers",   high_risk,   help="Churn probability >= 70%")    
        r2.metric("🟠 Medium Risk Customers", medium_risk, help="Churn probability 40% - 69%")  
        r3.metric("🟢 Low Risk Customers",    low_risk,    help="Churn probability < 40%")     

        st.markdown("---")                           

        st.subheader("💡 Key Insights from This Prediction Run")  

        st.markdown(f"""
    - **{churn_rate_pred}%** of the analysed customers are predicted to **churn** — that is **{churn_count_pred} customers** at risk.
    - **{high_risk} High Risk customers** (churn probability ≥ 70%) need **immediate retention action** such as special offers or personal outreach.
    - **{medium_risk} Medium Risk customers** (40–69% probability) should be monitored and engaged with loyalty rewards.
    - **{low_risk} Low Risk customers** are loyal — focus on maintaining their satisfaction to keep them that way.
    - Customers predicted to churn have an average monthly charge of **₹{avg_charge_churn}** compared to **₹{avg_charge_stay}** for stayers — higher bills are a strong churn driver.
    - The model's average predicted churn probability across all customers is **{avg_churn_prob}%**.
        """)                                         

        st.markdown("---")                           

        st.subheader("✅ Recommendations Based on Predictions")  

        st.success(f"""
    **Immediate Actions (for {high_risk} High Risk customers):**
    ➡️ Call or email these customers with a personalised retention offer within 48 hours.
    ➡️ Offer a discounted plan, upgrade, or loyalty reward to keep them engaged.

    **Short-Term Actions (for {medium_risk} Medium Risk customers):**
    ➡️ Send satisfaction surveys to understand their pain points.
    ➡️ Offer flexible plan changes or bill discounts before they escalate to High Risk.

    **Long-Term Strategy (based on data patterns):**
    ➡️ Encourage month-to-month customers to switch to annual contracts with incentives.
    ➡️ Review pricing for customers paying above the average monthly charge to reduce churn pressure.
    ➡️ Strengthen onboarding for new customers — churn is highest in the first 6 months.
        """)                                         

        st.markdown("---")                           

        st.subheader("📄 Full Conclusion Report")    

        html_report = f"""
        <div style="font-family: 'Segoe UI', sans-serif; max-width: 900px; margin: auto;">

            <div style="background: linear-gradient(135deg, #1B6CA8, #0D4A7A);
                        border-radius: 12px; padding: 24px 30px; margin-bottom: 20px; color: white;">
                <h2 style="margin:0; font-size:22px; letter-spacing:1px;">
                    📊 Churn Prediction Conclusion Report
                </h2>
                <p style="margin:6px 0 0 0; opacity:0.85; font-size:14px;">
                    Generated from prediction results · Logistic Regression Model
                </p>
            </div>

            <div style="display:flex; gap:16px; margin-bottom:20px; flex-wrap:wrap;">
                <div style="flex:1; min-width:160px; background:#f0f4f8; border-left:5px solid #1B6CA8;
                            border-radius:10px; padding:18px 20px;">
                    <div style="font-size:13px; color:#1B6CA8; font-weight:600; text-transform:uppercase; letter-spacing:.5px;">
                        Total Analysed
                    </div>
                    <div style="font-size:32px; font-weight:700; color:#0D4A7A; margin-top:4px;">
                        {total_pred}
                    </div>
                    <div style="font-size:12px; color:#888;">customers</div>
                </div>
                <div style="flex:1; min-width:160px; background:#f0f4f8; border-left:5px solid #E8543A;
                            border-radius:10px; padding:18px 20px;">
                    <div style="font-size:13px; color:#1B6CA8; font-weight:600; text-transform:uppercase; letter-spacing:.5px;">
                        Predicted Churn
                    </div>
                    <div style="font-size:32px; font-weight:700; color:#0D4A7A; margin-top:4px;">
                        {churn_count_pred}
                    </div>
                    <div style="font-size:12px; color:#888;">{churn_rate_pred}% of total</div>
                </div>
                <div style="flex:1; min-width:160px; background:#f0f4f8; border-left:5px solid #45B29D;
                            border-radius:10px; padding:18px 20px;">
                    <div style="font-size:13px; color:#1B6CA8; font-weight:600; text-transform:uppercase; letter-spacing:.5px;">
                        Predicted Stay
                    </div>
                    <div style="font-size:32px; font-weight:700; color:#0D4A7A; margin-top:4px;">
                        {stay_count_pred}
                    </div>
                    <div style="font-size:12px; color:#888;">{round(100 - churn_rate_pred, 1)}% of total</div>
                </div>
                <div style="flex:1; min-width:160px; background:#f0f4f8; border-left:5px solid #F5A623;
                            border-radius:10px; padding:18px 20px;">
                    <div style="font-size:13px; color:#1B6CA8; font-weight:600; text-transform:uppercase; letter-spacing:.5px;">
                        Avg Churn Prob
                    </div>
                    <div style="font-size:32px; font-weight:700; color:#0D4A7A; margin-top:4px;">
                        {avg_churn_prob}%
                    </div>
                    <div style="font-size:12px; color:#888;">across all customers</div>
                </div>
            </div>

            <div style="background:#f0f4f8; border-radius:10px; padding:20px 24px; margin-bottom:20px;">
                <h3 style="margin:0 0 14px 0; color:#0D4A7A; font-size:16px;">⚠️ Risk Segmentation</h3>
                <div style="display:flex; gap:12px; flex-wrap:wrap;">
                    <div style="flex:1; min-width:140px; background:#E8543A; border-radius:8px;
                                padding:14px 18px; color:white; text-align:center;">
                        <div style="font-size:11px; opacity:.8; text-transform:uppercase; letter-spacing:.5px;">High Risk</div>
                        <div style="font-size:28px; font-weight:700; margin:4px 0;">{high_risk}</div>
                        <div style="font-size:11px; opacity:.75;">≥ 70% churn prob</div>
                    </div>
                    <div style="flex:1; min-width:140px; background:#F5A623; border-radius:8px;
                                padding:14px 18px; color:white; text-align:center;">
                        <div style="font-size:11px; opacity:.8; text-transform:uppercase; letter-spacing:.5px;">Medium Risk</div>
                        <div style="font-size:28px; font-weight:700; margin:4px 0;">{medium_risk}</div>
                        <div style="font-size:11px; opacity:.75;">40% – 69%</div>
                    </div>
                    <div style="flex:1; min-width:140px; background:#45B29D; border-radius:8px;
                                padding:14px 18px; color:white; text-align:center;">
                        <div style="font-size:11px; opacity:.8; text-transform:uppercase; letter-spacing:.5px;">Low Risk</div>
                        <div style="font-size:28px; font-weight:700; margin:4px 0;">{low_risk}</div>
                        <div style="font-size:11px; opacity:.75;">below 40%</div>
                    </div>
                </div>
            </div>

            <div style="background:#f0f4f8; border-radius:10px; padding:20px 24px; margin-bottom:20px;">
                <h3 style="margin:0 0 14px 0; color:#0D4A7A; font-size:16px;">💡 Key Insights</h3>
                <ul style="margin:0; padding-left:20px; color:#333; line-height:1.9; font-size:14px;">
                    <li><b>{churn_rate_pred}%</b> of customers are predicted to churn — <b>{churn_count_pred} customers</b> at risk.</li>
                    <li><b>{high_risk} High Risk customers</b> (≥ 70% probability) need <b>immediate retention action.</b></li>
                    <li>Customers predicted to churn pay an average of <b>₹{avg_charge_churn}/month</b>
                        vs <b>₹{avg_charge_stay}/month</b> for stayers — higher bills strongly drive churn.</li>
                    <li>Average churn probability across all customers is <b>{avg_churn_prob}%.</b></li>
                    <li><b>{low_risk} Low Risk customers</b> are loyal — maintain their satisfaction.</li>
                </ul>
            </div>

            <div style="background: linear-gradient(135deg, #1B6CA8, #0D4A7A);
                        border-radius:10px; padding:20px 24px; color:white; margin-bottom:6px;">
                <h3 style="margin:0 0 14px 0; font-size:16px;">✅ Recommendations</h3>
                <ul style="margin:0; padding-left:20px; line-height:1.9; font-size:14px; opacity:.95;">
                    <li>Contact <b>{high_risk} High Risk</b> customers with personalised retention offers within 48 hours.</li>
                    <li>Engage <b>{medium_risk} Medium Risk</b> customers with surveys and loyalty rewards.</li>
                    <li>Encourage month-to-month customers to switch to annual contracts with incentives.</li>
                    <li>Review pricing for customers paying above average monthly charges.</li>
                    <li>Strengthen onboarding for new customers — churn is highest in the first 6 months.</li>
                </ul>
            </div>

        </div>
        """  

        components.html(html_report, height=820, scrolling=True)  

        st.markdown("---")                           

        st.subheader("⬇️ Download Options")          

        dl_a, dl_b = st.columns(2)                   

        with dl_a:
            csv_clean_tab4 = result_df.copy()                              
            csv_clean_tab4['Prediction'] = csv_clean_tab4['Prediction'].replace({'🔴 Churn': 'Churn', '🟢 Stay': 'Stay'})  
            csv_preds_tab4 = csv_clean_tab4.to_csv(index=False).encode('utf-8')  
            st.download_button(
                "⬇️ Download Predictions Only CSV",   
                data=csv_preds_tab4,                  
                file_name="churn_predictions.csv",    
                mime="text/csv",                      
                use_container_width=True,             
                key="dl_preds_tab4"                   
            )

        with dl_b:
            blank_row  = pd.DataFrame([[""] * len(csv_clean_tab4.columns)], columns=csv_clean_tab4.columns)  
            conc_block = pd.DataFrame(                
                [[""] * len(csv_clean_tab4.columns)] * len(conclusion_lines),
                columns=csv_clean_tab4.columns
            )
            conc_block.iloc[:, 0] = conclusion_lines  
            combined_df = pd.concat([csv_clean_tab4, blank_row, conc_block], ignore_index=True)  
            csv_combined_tab4 = combined_df.to_csv(index=False).encode('utf-8')  

            st.download_button(
                "⬇️ Download Predictions + Conclusion CSV",  
                data=csv_combined_tab4,               
                file_name="churn_predictions_with_conclusion.csv",  
                mime="text/csv",                      
                use_container_width=True,             
                key="dl_combined_tab4"                
            )

    # FOOTER

    st.markdown("---")                               
    st.markdown(
        "<center><small>Customer Churn Prediction System</small></center>",
        unsafe_allow_html=True                       
    )