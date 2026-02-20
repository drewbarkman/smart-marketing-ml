import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier


class UserPredictor():
    def __init__(self):
        self.xcols_num = ['age', 'past_purchase_amt', '/laptop.html', '/cleats.html', '/tablet.html', '/blender.html', '/keyboard.html', '/laptop.html_seconds', '/cleats.html_seconds', '/tablet.html_seconds', '/blender.html_seconds', '/keyboard.html_seconds', '/laptop.html_date', '/tablet.html_date', '/keyboard.html_date', 'distinct_page_visits']
        self.xcols_cat = ['badge']
        self.xcols = self.xcols_num + self.xcols_cat
        self.ycol = 'y'

        numeric_transformer = Pipeline([
            ('impute', SimpleImputer(strategy='mean')),
        ])
                
        self.col_transformer = make_column_transformer(
            (numeric_transformer, self.xcols_num),
            (OneHotEncoder(), self.xcols_cat)
            )

        self.model = Pipeline([
            ('ctr', self.col_transformer),
            ('randfor', RandomForestClassifier())])

    def fit(self, user_df, logs_df, y_df):
        user_w_logs_df = self.add_logs_as_features(user_df, logs_df)
        full_df = user_w_logs_df.merge(y_df, on = 'user_id', how = 'left')
        self.model.fit(full_df[self.xcols], full_df[self.ycol])
    
    def predict(self, user_df, logs_df):
        user_w_logs_df = self.add_logs_as_features(user_df, logs_df)
        y_pred = self.model.predict(user_w_logs_df[self.xcols])
        return y_pred
    
    def add_logs_as_features(self, user_df, logs_df):
        logs_df['date'] = logs_df['date'].replace('2/29/2021', '2/28/2021')
        logs_df['date'] = pd.to_datetime(logs_df['date'], format='%m/%d/%Y', dayfirst=False)
        logs_df['days_since_click'] = (logs_df["date"] - logs_df["date"].min()).dt.days
        
        updated_user_df = user_df.copy()
        
        distinct_page_visits = logs_df.groupby('user_id')['url'].nunique().rename('distinct_page_visits')
        updated_user_df = updated_user_df.merge(distinct_page_visits, on = 'user_id', how = 'left').fillna(0)

        for url in logs_df['url'].value_counts().index:
            url_visit_count = logs_df[logs_df['url'] == url].groupby('user_id')['url'].count().rename(url)
            url_seconds = logs_df[logs_df['url'] == url].groupby('user_id')['seconds'].sum().rename(f'{url}_seconds')
            url_most_recent_date = logs_df[logs_df['url'] == url].groupby('user_id')['days_since_click'].min().rename(f'{url}_date')

            updated_user_df = updated_user_df.merge(url_visit_count, on = 'user_id', how = 'left').fillna(0)
            updated_user_df = updated_user_df.merge(url_seconds, on = 'user_id', how = 'left').fillna(0)
            updated_user_df = updated_user_df.merge(url_most_recent_date, on = 'user_id', how = 'left')

        return updated_user_df