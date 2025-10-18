#!/usr/bin/env python
# coding: utf-8

# # Task
# Analyze the solar power generation data from "input_data.csv" to detect and visualize anomalies such as flattened power curves and sudden drops. Explain the findings and provide the analysis in a well-commented Python script with necessary dependencies.

# # Load the data
# 
# 
# 

# In[1]:


#importing Libraries 
import pandas as pd
#Loading the Dataset
df_data = pd.read_csv('input_data.csv')


# In[2]:


#Displaying First 5 rows
display(df_data.head())


# In[3]:


#Displaying last 5 rows 
display(df_data.tail())


# ## Data preprocessing
# 
# 
# Convert the `time` column to datetime objects, extract date and time components, and handle missing values or outliers.
# 

# In[4]:


#Converting time column to datetime objects 
df_data['time'] = pd.to_datetime(df_data['time'])
df_data['date'] = df_data['time'].dt.date
df_data['time_of_day'] = df_data['time'].dt.time
#Checking Null Values 
display(df_data.isnull().sum())


# 
# Since there are no missing values, examine descriptive statistics of numerical columns to identify potential outliers.
# 
# 

# In[5]:


#Checking statistical Analysis
display(df_data[['current', 'voltage', 'power', 'sunlight', 'performance']].describe())


# ## Exploratory data analysis (eda)
# 
# 
# Visualize the power generation curves for different channels and days to understand typical patterns and identify potential anomalies through visual inspection.
# 

# 
# Group the DataFrame by date and channel, then iterate through each group to plot the power generation curve.
# 
# 

# In[6]:


import matplotlib.pyplot as plt
# Group by date and channel
grouped = df_data.groupby(['date', 'channel'])
#plot power generation
for (date, channel), group in grouped:
    plt.figure(figsize=(10, 6))
    plt.plot(group['time_of_day'].astype(str), group['power'])
    plt.title(f'Power Generation for Date: {date}, Channel: {channel}')
    plt.xlabel('Time of Day')
    plt.ylabel('Power')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# ## Anomaly detection
# 
# 
# Develop a method to programmatically detect flattened power curves and sudden drops based on the characteristics described.
# 

# 
# Define functions to detect flattened curves and sudden drops, then iterate through the grouped data to apply these functions and store anomalies.
# 
# 

# In[7]:


#Function to detect if the power generation curve is flattened
def detect_flattened_curve(power_data, threshold=10):
    """Detects if a power curve is flattened."""
    # A simple approach: check if the standard deviation of power is below a threshold
    return power_data.std() < threshold
# Function to detect sudden drops in power generation
def detect_sudden_drop(power_data, threshold_percentage=0.5, window_size=4):
    """Detects sudden drops in a power curve."""
    # Calculate the percentage change in power
    power_change = power_data.pct_change().dropna()
    # Identify large negative changes within a sliding window
    rolling_min = power_change.rolling(window=window_size).min()
    return (rolling_min < -threshold_percentage).any()

# List to store detected anomalies
anomalies = []

#Loop through each group
for (date, channel), group in grouped:
    power_data = group['power']
    # Check for flattened power curve anomaly
    if detect_flattened_curve(power_data):
        anomalies.append({'date': date, 'channel': channel, 'anomaly_type': 'flattened_curve'})
    # Check for sudden drop anomaly
    if detect_sudden_drop(power_data):
        anomalies.append({'date': date, 'channel': channel, 'anomaly_type': 'sudden_drop'})

# Convert anomalies to a DataFrame for easier viewing
anomalies_df = pd.DataFrame(anomalies)
display(anomalies_df)


# ## Visualize anomalies
# 
# ### Subtask:
# Plot the power generation curves for the identified anomalous days or channels, highlighting the detected anomalies.
# 

# **Reasoning**:
# Iterate through the anomalies, filter the original dataframe for each anomaly's date and channel, and plot the power curve, highlighting the anomaly details in the plot title.
# 
# 

# In[8]:


# Extract anomaly details: date, channel, and type
for index, anomaly in anomalies_df.iterrows():
    anomaly_date = anomaly['date']
    anomaly_channel = anomaly['channel']
    anomaly_type = anomaly['anomaly_type']
    # Filter the main dataset for the specific date and channel of the anomaly
    filtered_df = df_data[(df_data['date'] == anomaly_date) & (df_data['channel'] == anomaly_channel)]
    
    # Create a plot to visualize the power generation curve for the anomaly
    plt.figure(figsize=(10, 6))
    plt.plot(filtered_df['time_of_day'].astype(str), filtered_df['power'])
    plt.title(f'Anomaly: {anomaly_type} on {anomaly_date} for Channel {anomaly_channel}')
    plt.xlabel('Time of Day')
    plt.ylabel('Power')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# In[9]:


#Checking Correlation 
#Importing library for plotting
import seaborn as sns

plt.figure(figsize=(6, 4))
sns.scatterplot(data=df_data, x='sunlight', y='power', alpha=0.5)
plt.title('Correlation between Sunlight and Power')
plt.xlabel('Sunlight')
plt.ylabel('Power')
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(data=df_data, x='voltage', y='power', hue='current', palette='viridis')
plt.title('Voltage vs Power (colored by Current)')
plt.xlabel('Voltage')
plt.ylabel('Power')
plt.show()

print("Correlation Matrix:")
print(df_data[['power', 'sunlight', 'voltage', 'current']].corr())


# In[10]:


# Channel Classification 
def classify_performance(p):
    if p > 80:
        return 'Excellent'
    elif 60 <= p <= 80:
        return 'Good'
    else:
        return 'Poor'
df_data['performance_label'] = df_data['performance'].apply(classify_performance)


# In[11]:


#Importing Libraries
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


# In[12]:


X = df_data[['voltage', 'current', 'sunlight']]
y = df_data['performance_label']

y_encoded = y.astype('category').cat.codes
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ## Explain findings
# 
# 
# Summarize the types of anomalies found, their frequency, and potential impact. Provide insights into possible causes based on the data.
# 

# 
# Analyze the anomalies_df to summarize the types and frequencies of anomalies and then use the information to discuss potential causes and impacts.
# 
# 

# In[13]:


#Analyze anomalies_df for types and frequency
anomaly_counts = anomalies_df['anomaly_type'].value_counts()
print("Anomaly Types and Frequencies:")
print(anomaly_counts)

# potential causes and impacts (based on previous visualizations and general knowledge)
print("\nPotential Causes and Impacts of Anomalies:")

print("\nFlattened Curves:")
print("- Potential Causes: Could be due to consistent cloud cover throughout the day, equipment issues limiting maximum output (e.g., inverter problems), or intentional curtailment.")
print("- Potential Impact: Significant reduction in total energy yield for the day.")

print("\nSudden Drops:")
print("- Potential Causes: May be caused by sudden changes in weather (e.g., a storm passing over), temporary shading, grid fluctuations or disconnections, or abrupt equipment failure.")
print("- Potential Impact: Interruption of power supply, potential instability in the grid, and reduced energy generation during the drop.")


# In[14]:


# --- Anomaly Detection Functions ---
# Define a function to detect flattened power curves.
def detect_flattened_curve(power_data, threshold=10):
    """
    Detects if a power curve is flattened.

    A flattened curve is characterized by low variation in power output over time.
    This function checks if the standard deviation of the power data is below a specified threshold.

    Args:
        power_data (pd.Series): A Series containing power generation data for a specific period.
        threshold (float): The standard deviation threshold below which a curve is considered flattened.

    Returns:
        bool: True if the curve is detected as flattened, False otherwise.
    """
    # Calculate the standard deviation of the power data.
    return power_data.std() < threshold

# Define a function to detect sudden drops in the power curve.
def detect_sudden_drop(power_data, threshold_percentage=0.5, window_size=4):
    """
    Detects sudden drops in a power curve.

    A sudden drop is identified by a significant negative percentage change in power
    within a defined rolling window.

    Args:
        power_data (pd.Series): A Series containing power generation data for a specific period.
        threshold_percentage (float): The negative percentage change threshold to identify a sudden drop.
        window_size (int): The number of data points in the rolling window to calculate change.

    Returns:
        bool: True if a sudden drop is detected, False otherwise.
    """
    # Calculate the percentage change in power over consecutive time points.
    power_change = power_data.pct_change().dropna()
    # Calculate the minimum percentage change within a rolling window.
    rolling_min = power_change.rolling(window=window_size).min()
    # Check if any of the minimum changes in the rolling window are below the threshold.
    return (rolling_min < -threshold_percentage).any()

# --- Anomaly Detection Application ---
# Group the data by date and channel to analyze each power curve individually.
grouped = df_data.groupby(['date', 'channel'])

# Initialize a list to store detected anomalies.
anomalies = []

# Iterate through each group (date and channel) and apply anomaly detection functions.
for (date, channel), group in grouped:
    power_data = group['power']

    # Detect flattened curves.
    if detect_flattened_curve(power_data):
        anomalies.append({'date': date, 'channel': channel, 'anomaly_type': 'flattened_curve'})

    # Detect sudden drops.
    if detect_sudden_drop(power_data):
        anomalies.append({'date': date, 'channel': channel, 'anomaly_type': 'sudden_drop'})

# Convert the list of anomalies into a DataFrame for structured storage and analysis.
anomalies_df = pd.DataFrame(anomalies)

# --- Explain Findings (as comments) ---
# Anomaly Types and Frequencies:
# Analyze the count of each anomaly type detected.
anomaly_counts = anomalies_df['anomaly_type'].value_counts()
# print("\nAnomaly Types and Frequencies:")
# print(anomaly_counts)

# Potential Causes and Impacts of Anomalies:
# These insights are based on the characteristics of the detected anomalies and general knowledge
# of solar power generation systems.

# Flattened Curves:
# - Potential Causes: Could be due to consistent cloud cover throughout the day,
#   equipment issues limiting maximum output (e.g., inverter problems), or intentional curtailment.
# - Potential Impact: Significant reduction in total energy yield for the day.

# Sudden Drops:
# - Potential Causes: May be caused by sudden changes in weather (e.g., a storm passing over),
#   temporary shading, grid fluctuations or disconnections, or abrupt equipment failure.
# - Potential Impact: Interruption of power supply, potential instability in the grid,
#   and reduced energy generation during the drop.


# --- Visualization of Anomalies ---
# Iterate through each detected anomaly and plot the corresponding power curve.
for index, anomaly in anomalies_df.iterrows():
    anomaly_date = anomaly['date']
    anomaly_channel = anomaly['channel']
    anomaly_type = anomaly['anomaly_type']

    # Filter the original DataFrame to get the data for the specific anomalous date and channel.
    filtered_df = df_data[(df_data['date'] == anomaly_date) & (df_data['channel'] == anomaly_channel)]

    # Create a figure and axes for the plot.
    plt.figure(figsize=(10, 6))
    # Plot the power generation over time of day.
    plt.plot(filtered_df['time_of_day'].astype(str), filtered_df['power'])

    # Set the title of the plot to indicate the anomaly type, date, and channel.
    plt.title(f'Anomaly: {anomaly_type} on {anomaly_date} for Channel {anomaly_channel}')
    # Set the labels for the x and y axes.
    plt.xlabel('Time of Day')
    plt.ylabel('Power')
    # Rotate x-axis labels for better readability.
    plt.xticks(rotation=45)
    # Adjust layout to prevent labels from overlapping.
    plt.tight_layout()

    # Save the plot to a file instead of displaying it directly.
    # Use a descriptive filename including anomaly type, date, and channel.
    filename = f'anomaly_{anomaly_type}_{anomaly_date}_channel_{anomaly_channel}.png'
    plt.savefig(filename)

    # Close the figure to free up memory.
    plt.close()


# ## Summary:
# 
# ### Data Analysis Key Findings
# 
# *   The analysis successfully identified 28 instances of "flattened curves" and 24 instances of "sudden drops" in the solar power generation data.
# *   Visualizations were generated and saved for each detected anomaly, providing a clear picture of the power generation profile during these events.
# 
# ### Insights or Next Steps
# 
# *   Investigate the specific dates and channels identified with anomalies to correlate them with external factors (e.g., weather reports, maintenance logs) to confirm potential causes.
# *   Refine the anomaly detection thresholds and methods based on domain expertise and feedback to improve accuracy and reduce false positives.
# 
