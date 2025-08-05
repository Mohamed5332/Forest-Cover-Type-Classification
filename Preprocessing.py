from sklearn.model_selection import train_test_split
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

random_model = RandomForestClassifier(n_estimators =  1000, min_samples_split =  3, min_samples_leaf= 1, max_features = 'sqrt', max_depth = 30, criterion= 'log_loss', bootstrap= False, random_state = 42)

data = pd.read_csv('train.csv')

columns = [
    'Elevation',
    'Aspect',
    'Slope',
    'Horizontal_Distance_To_Hydrology',
    'Vertical_Distance_To_Hydrology',
    'Horizontal_Distance_To_Roadways',
    'Hillshade_9am',
    'Hillshade_Noon',
    'Hillshade_3pm',
    'Horizontal_Distance_To_Fire_Points'
]

other_columns = [
    'Elevation', 'Aspect', 'Slope',
    'Horizontal_Distance_To_Hydrology', 'Vertical_Distance_To_Hydrology',
    'Horizontal_Distance_To_Roadways', 'Hillshade_9am', 'Hillshade_Noon',
    'Hillshade_3pm', 'Horizontal_Distance_To_Fire_Points',
    'net_hyd_distance', 'mean_distance_aminity',
    'closeness1', 'closeness2', 'closeness3',
    'Elevation_roadways', 'Elevation_vd', 'Elevation_hd',
    'Aspect_sin', 'Aspect_cos'
]


def detecting_low_importance_features(data) : 
    for col in data.columns :
        if data[col].std() == 0 :
            print(col)
            data.drop(columns = col , inplace = True)



def splitting_data(data):
    x = data.drop(columns=['Cover_Type'])
    y = data['Cover_Type']
    x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, stratify=y, random_state=42)
    return x_train, x_test, y_train, y_test

def feature_engineering(x_train , x_test):
    x_train["net_hyd_distance"]=np.sqrt(x_train["Vertical_Distance_To_Hydrology"]**2 + x_train["Horizontal_Distance_To_Hydrology"]**2)
    x_test["net_hyd_distance"]=np.sqrt(x_test["Vertical_Distance_To_Hydrology"]**2 + x_test["Horizontal_Distance_To_Hydrology"]**2)
    x_train["mean_distance_aminity"] = (x_train["Horizontal_Distance_To_Hydrology"] + x_train["Horizontal_Distance_To_Roadways"] + x_train["Horizontal_Distance_To_Fire_Points"])/3
    x_test["mean_distance_aminity"] = (x_test["Horizontal_Distance_To_Hydrology"] + x_test["Horizontal_Distance_To_Roadways"] + x_test["Horizontal_Distance_To_Fire_Points"])/3
    x_train["closeness1"] = x_train["Horizontal_Distance_To_Hydrology"] - x_train["Horizontal_Distance_To_Roadways"]
    x_train["closeness2"] = x_train["Horizontal_Distance_To_Hydrology"] - x_train["Horizontal_Distance_To_Fire_Points"]
    x_train["closeness3"] = x_train["Horizontal_Distance_To_Roadways"] - x_train["Horizontal_Distance_To_Fire_Points"]
    x_test["closeness1"] = x_test["Horizontal_Distance_To_Hydrology"] - x_test["Horizontal_Distance_To_Roadways"]
    x_test["closeness2"] = x_test["Horizontal_Distance_To_Hydrology"] - x_test["Horizontal_Distance_To_Fire_Points"]
    x_test["closeness3"] = x_test["Horizontal_Distance_To_Roadways"] - x_test["Horizontal_Distance_To_Fire_Points"]
    x_train["Elevation_roadways"] = x_train["Elevation"] - .02*x_train["Horizontal_Distance_To_Roadways"]
    x_train["Elevation_vd"] = x_train["Elevation"] - x_train["Vertical_Distance_To_Hydrology"]
    x_train["Elevation_hd"] = x_train["Elevation"] - .2*x_train["Horizontal_Distance_To_Hydrology"]
    x_test["Elevation_roadways"] = x_test["Elevation"] - .02*x_test["Horizontal_Distance_To_Roadways"]
    x_test["Elevation_vd"] = x_test["Elevation"] - x_test["Vertical_Distance_To_Hydrology"]
    x_test["Elevation_hd"] = x_test["Elevation"] - .2*x_test["Horizontal_Distance_To_Hydrology"]
    x_train['Aspect_sin'] = np.sin(np.deg2rad(x_train['Aspect']))
    x_train['Aspect_cos'] = np.cos(np.deg2rad(x_train['Aspect']))
    x_test['Aspect_sin'] = np.sin(np.deg2rad(x_test['Aspect']))
    x_test['Aspect_cos'] = np.cos(np.deg2rad(x_test['Aspect']))




def scaling(x_train , x_test) : 
    from sklearn.preprocessing import StandardScaler
    std = StandardScaler()
    x_train[other_columns] = std.fit_transform(x_train[other_columns])
    x_test[other_columns] = std.transform(x_test[other_columns])
    print("data scalled already......")
    print(std)
    return std 


def outliers_handling(columns, data):
    target_col = data.columns[-1]
    for col in columns:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        IQR = q3 - q1
        lower_bound = q1 - 1.5 * IQR
        upper_bound = q3 + 1.5 * IQR

        outlier_mask = (data[col] > upper_bound) | (data[col] < lower_bound)

        for i in data[outlier_mask].index:
            label = data.loc[i, target_col]
            group_mean = data[data[target_col] == label][col].median()
            data.at[i, col] = group_mean


def grade(model, x_train, y_train, x_test, y_test, title="Model Evaluation"):
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    print(f"\n {title}")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Macro F1 Score :", round(f1_score(y_test, y_pred, average='macro'), 4))
    print("Weighted F1 Score :", round(f1_score(y_test, y_pred, average='weighted'), 4))

    print("\n Classification Report:\n")
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f" Confusion Matrix - {title}")
    plt.show()


def preprocessing_modeling(data):
    data.drop(columns=['Id'] , inplace= True )
    detecting_low_importance_features(data)
    outliers_handling(columns , data)
    x_train, x_test, y_train, y_test = splitting_data(data)
    feature_engineering(x_train, x_test)
    std = scaling(x_train , x_test)  
    grade(random_model,x_train, y_train, x_test, y_test)
    return random_model, std , x_train
    
random_model , std  , x_train= preprocessing_modeling(data)

import joblib
joblib.dump(random_model, './rf_model.joblib')
joblib.dump(std, './scaler.joblib')
joblib.dump(list(x_train.columns), 'features.joblib')
print("Model and scaler have been saved successfully!")
