#!/usr/bin/env python
# coding: utf-8

# In[1]:


#1. Importing necessary libraries.
import os+
import re
import nltk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from wordcloud import WordCloud, STOPWORDS
from sklearn.preprocessing import LabelEncoder

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings 
warnings.filterwarnings('ignore')


# In[2]:


get_ipython().system('pip install wordcloud')


# In[3]:


#1. Importing necessary libraries.
import os
import re
import nltk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from wordcloud import WordCloud, STOPWORDS
from sklearn.preprocessing import LabelEncoder

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings 
warnings.filterwarnings('ignore')


# In[4]:


# <p style="background: #1163ff; font-family: 'Trebuchet MS', Arial, sans-serif; color: #ffce00; text-align: center; font-size: 24px; font-weight: bold; line-height: 1; border-radius: 50% 0 / 350PX 50%; margin-bottom: 20px; padding: 20px; box-shadow: 0px 8px 12px rgba(0, 0, 0, 0.4);">2. Loading data, and converting it into a DataFrame.</p>


# In[5]:


import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


# In[8]:


data = pd.read_csv('spam.csv', encoding="ISO-8859-1")


# In[9]:


df = pd.DataFrame(data)


# In[10]:


df.head()


# In[11]:


# Removing 'Unnamed' columns.
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]


# In[12]:


# Renaming columns 'v1' and 'v2' into 'target' and 'text'.
df.rename(columns={'v1': 'target', 'v2': 'text'}, inplace=True)


# In[13]:


df.head()


# In[14]:


df.shape


# In[15]:


df.info()


# In[16]:


df['target'].unique()


# In[17]:


len(df['text'].unique())


# In[18]:


category_counts = df['target'].value_counts()
print(category_counts)


# In[19]:


df.describe()


# In[20]:


fig = px.bar(category_counts, x=category_counts.index, y=category_counts.values, 
             labels={'x': 'Category', 'y': 'Count'}, 
             title='Ratio of Spam vs Ham')
fig.show()


# In[21]:


def add_text_length_features(df):
    df['num_characters'] = df['text'].apply(len)
    df['num_words'] = df['text'].apply(lambda text: len(word_tokenize(text)))
    df['num_sentences'] = df['text'].apply(lambda text: len(sent_tokenize(text)))
    return df


# In[22]:


df = add_text_length_features(df)


# In[23]:


import nltk
nltk.download('punkt')


# In[24]:


from nltk.tokenize import word_tokenize, sent_tokenize

def add_text_length_features(df):
    df['num_characters'] = df['text'].apply(len)
    df['num_words'] = df['text'].apply(lambda text: len(word_tokenize(text)))
    df['num_sentences'] = df['text'].apply(lambda text: len(sent_tokenize(text)))
    return df


# In[25]:


df = add_text_length_features(df)


# In[26]:


text_length_stats = df[['num_characters', 'num_words', 'num_sentences']].describe()
print(text_length_stats)


# In[27]:


ham_stats = df[df['target'] == 'ham'][['num_characters', 'num_words', 'num_sentences']].describe()
print("\nSummary Statistics for Legitimate Messages (Ham)")
print(ham_stats)


# In[28]:


spam_stats = df[df['target'] == 'spam'][['num_characters', 'num_words', 'num_sentences']].describe()
print("\nSummary Statistics for Spam Messages")
print(spam_stats)


# In[29]:


sns.set(style="whitegrid")

# Ploting histograms for text length features.
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# For number of characters.
sns.histplot(df['num_characters'], bins=30, kde=True, ax=axes[0, 0])
axes[0, 0].set_title('Distribution of Number of Characters')
axes[0, 0].set_xlabel('Number of Characters')
axes[0, 0].set_ylabel('Frequency')

# For number of words.
sns.histplot(df['num_words'], bins=30, kde=True, ax=axes[0, 1])
axes[0, 1].set_title('Distribution of Number of Words')
axes[0, 1].set_xlabel('Number of Words')
axes[0, 1].set_ylabel('Frequency')

# For number of sentences.
sns.histplot(df['num_sentences'], bins=30, kde=True, ax=axes[1, 0])
axes[1, 0].set_title('Distribution of Number of Sentences')
axes[1, 0].set_xlabel('Number of Sentences')
axes[1, 0].set_ylabel('Frequency')

axes[1, 1].axis('off')

# Displaying.
plt.tight_layout()
plt.show()


# In[30]:


plt.figure(figsize=(10, 6))

# Ploting histogram for ham emails.
sns.histplot(df[df['target'] == 'ham']['num_characters'], color='blue', label='Legitimate (Ham)', kde=True)

# Ploting the histogram for spam emails.
sns.histplot(df[df['target'] == 'spam']['num_characters'], color='red', label='Spam', kde=True)

plt.xlabel('Number of Characters', fontsize=14)
plt.ylabel('Frequency', fontsize=14)
plt.title('Distribution of Number of Characters by Message Type', fontsize=16, fontweight='bold')

plt.legend()

sns.set(style='whitegrid')

plt.show()


# In[31]:


plt.figure(figsize=(10, 6))

# Plot the histogram for ham messages in blue.
sns.histplot(df[df['target'] == 'ham']['num_words'], color='blue', label='Legitimate (Ham)', kde=True)

# Plot the histogram for spam messages in red.
sns.histplot(df[df['target'] == 'spam']['num_words'], color='red', label='Spam', kde=True)

plt.xlabel('Number of Words', fontsize=14)
plt.ylabel('Frequency', fontsize=14)
plt.title('Distribution of Number of Words by Message Type', fontsize=16, fontweight='bold')

plt.legend()

sns.set(style='whitegrid')

plt.show()


# In[32]:


sns.set(style='ticks', color_codes=True)
g = sns.pairplot(df, hue='target', diag_kind='kde', markers=["o", "s"], 
                 vars=['num_characters', 'num_words', 'num_sentences'])

g.fig.suptitle("Pairplot of Data by Message Type", fontsize=16, fontweight='bold')
plt.subplots_adjust(top=0.9)

g._legend.set_title('Message Type')
for t, l in zip(g._legend.texts, ["Legitimate (Ham)", "Spam"]):
    t.set_text(l)

# Adjusting legend position.
g._legend.set_bbox_to_anchor([1, 1])

plt.show()


# In[33]:


label_encoder = LabelEncoder()
df['target_encoded'] = label_encoder.fit_transform(df['target'])


# In[34]:


correlation_matrix = df[['target_encoded', 'num_characters', 'num_words', 'num_sentences']].corr()
correlation_matrix


# In[35]:


plt.figure(figsize=(10, 6))
sns.set_theme(style='whitegrid', font_scale=1.2)

# Drawing heatmap.
heatmap = sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    linewidths=0.5,
    fmt=".2f",
    annot_kws={"size": 12}
)

# Adding title and ticks etc.
plt.title("Correlation Heatmap", fontsize=16, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

# Displaying heatmap.
plt.tight_layout()
plt.show()


# In[36]:


def convert_to_lowercase(text):
    return text.lower()


# In[37]:


def remove_punctuations(text):
    return re.sub(r'[^\w\s]', '', text)


# In[38]:


def remove_repeating_characters(text):
    return re.sub(r'(\w)\1+', r'\1', text)


# In[39]:


def remove_urls(text):
    return re.sub(r'http\S+', '', text)


# In[40]:


def remove_numerical_numbers(text):
    return re.sub(r'\d+', '', text)


# In[41]:


def remove_stop_words(text):
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in text.split() if word not in stop_words]
    return ' '.join(tokens)


# In[42]:


def preprocess_text(text):
    ps = PorterStemmer()
    tokens = [ps.stem(word) for word in text.split()]
    return ' '.join(tokens)


# In[43]:


cleaning_functions = [
    convert_to_lowercase,
    remove_punctuations,
    remove_repeating_characters,
    remove_urls,
    remove_numerical_numbers,
    remove_stop_words,
    preprocess_text
]


# In[44]:


for func in cleaning_functions:
    df['text'] = df['text'].apply(func)


# In[45]:


import nltk
nltk.download('stopwords')


# In[46]:


from nltk.corpus import stopwords


# In[47]:


stop_words = set(stopwords.words('english'))


# In[48]:


df.head()


# In[49]:


wc = WordCloud(width=1200, height=600, min_font_size=10, background_color='white')


# In[50]:


spam_wc = wc.generate(df[df['target'] == 'spam']['text'].str.cat(sep=" "))
plt.figure(figsize=(15, 6))
plt.title('Word Cloud for Spam Messages', fontsize=16, fontweight='bold', pad=20)
plt.imshow(spam_wc, interpolation='bilinear')
plt.axis('off')
plt.show()


# In[51]:


ham_wc = wc.generate(df[df['target'] == 'ham']['text'].str.cat(sep=" "))
plt.figure(figsize=(15, 6))
plt.title('Word Cloud for Legitimate (Ham) Messages', fontsize=16, fontweight='bold', pad=20)
plt.imshow(ham_wc, interpolation='bilinear')
plt.axis('off')
plt.show()


# In[52]:


all_wc = wc.generate(df['text'].str.cat(sep=" "))
plt.figure(figsize=(15, 6))
plt.title('Word Cloud for All Messages', fontsize=16, fontweight='bold', pad=20)
plt.imshow(all_wc, interpolation='bilinear')
plt.axis('off')
plt.show()


# In[53]:


vectorizer = TfidfVectorizer()


# In[54]:


X_text = vectorizer.fit_transform(df['text'])
X_features = df[['num_characters', 'num_words', 'num_sentences']].values
X = np.hstack((X_text.toarray(), X_features))


# In[55]:


y = df['target_encoded']


# In[56]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[57]:


models = [
    ('lr', LogisticRegression(max_iter=1000)),
    ('nb', MultinomialNB()),
    ('svc', SVC(probability=True)),
    ('dt', DecisionTreeClassifier()),
    ('rf', RandomForestClassifier())
]


# In[58]:


ensemble_model = VotingClassifier(estimators=models, voting='soft')


# In[59]:


ensemble_model.fit(X_train, y_train)


# In[60]:


y_pred = ensemble_model.predict(X_test)
y_pred


# In[61]:


accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)


# In[62]:


print(f'Accuracy: {accuracy}\n')
print('Classification Report:')
print(classification_rep)
print('Confusion Matrix:')
print(conf_matrix)


# In[64]:


plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()


# In[65]:


feature_importances = np.mean([
    model.feature_importances_ if hasattr(model, 'feature_importances_') else np.zeros(X_train.shape[1]) 
    for model in ensemble_model.estimators_
], axis=0)


# In[66]:


feature_names = vectorizer.get_feature_names_out().tolist() + ['num_characters', 'num_words', 'num_sentences']


# In[67]:


importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})


# In[68]:


top_features = importance_df.sort_values(by='Importance', ascending=False).head(20)


# In[69]:


print("Top 20 Feature Importances:")
print(top_features)


# In[70]:


plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=top_features)
plt.title('Top 20 Feature Importances')
plt.show()


# In[ ]:




