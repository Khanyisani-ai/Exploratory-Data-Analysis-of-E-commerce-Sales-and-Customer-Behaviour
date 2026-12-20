# Business Objectives:

The purpose of this study is to investigate customer behaviour,sales patterns, and business performance using statistical and exploratory data 
techniques. 

# Import Libraries: 


```python
import pandas as pd
import numpy as np
import missingno
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
```

To conduct this analysis I will use the 7 datasets and they include: 

* Maven Fuzzy Factory Data Dictionary 
* Products 
* Orders Mav
* Website Preview 
* Website Session 
* Order items 
* Order item refund

# Dictionary For Reference:


```python
df_dictionary = pd.read_csv('maven_fuzzy_factory_data_dictionary.csv')
df_dictionary.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Table</th>
      <th>Field</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>orders</td>
      <td>order_id</td>
      <td>Unique identifier for each order (PK)</td>
    </tr>
    <tr>
      <th>1</th>
      <td>orders</td>
      <td>created_at</td>
      <td>Timestamp when the order was placed</td>
    </tr>
    <tr>
      <th>2</th>
      <td>orders</td>
      <td>website_session_id</td>
      <td>Unique identifier for the website session (FK)</td>
    </tr>
    <tr>
      <th>3</th>
      <td>orders</td>
      <td>user_id</td>
      <td>Unique identifier for the user (FK)</td>
    </tr>
    <tr>
      <th>4</th>
      <td>orders</td>
      <td>primary_product_id</td>
      <td>Unique identifier for the primary product in t...</td>
    </tr>
  </tbody>
</table>
</div>



To see the number of columns and rows, I will use shape. 


```python
df_dictionary.shape
```




    (36, 3)



There are 3 columns to the maven fuzzy factory data dictionary dataframe. I can expand the viewability of the dataframe by printing the full thing, 
simply by removing .head()


```python
df_dictionary
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Table</th>
      <th>Field</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>orders</td>
      <td>order_id</td>
      <td>Unique identifier for each order (PK)</td>
    </tr>
    <tr>
      <th>1</th>
      <td>orders</td>
      <td>created_at</td>
      <td>Timestamp when the order was placed</td>
    </tr>
    <tr>
      <th>2</th>
      <td>orders</td>
      <td>website_session_id</td>
      <td>Unique identifier for the website session (FK)</td>
    </tr>
    <tr>
      <th>3</th>
      <td>orders</td>
      <td>user_id</td>
      <td>Unique identifier for the user (FK)</td>
    </tr>
    <tr>
      <th>4</th>
      <td>orders</td>
      <td>primary_product_id</td>
      <td>Unique identifier for the primary product in t...</td>
    </tr>
    <tr>
      <th>5</th>
      <td>orders</td>
      <td>items_purchased</td>
      <td>Number of items in the order</td>
    </tr>
    <tr>
      <th>6</th>
      <td>orders</td>
      <td>price_usd</td>
      <td>Total price for the items in the order</td>
    </tr>
    <tr>
      <th>7</th>
      <td>orders</td>
      <td>cogs_usd</td>
      <td>Cost of goods sold for the items in the order</td>
    </tr>
    <tr>
      <th>8</th>
      <td>order_items</td>
      <td>order_item_id</td>
      <td>Unique identifier for each order item (PK)</td>
    </tr>
    <tr>
      <th>9</th>
      <td>order_items</td>
      <td>created_at</td>
      <td>Timestamp when the order was placed</td>
    </tr>
    <tr>
      <th>10</th>
      <td>order_items</td>
      <td>order_id</td>
      <td>Unique identifier for the order the item belon...</td>
    </tr>
    <tr>
      <th>11</th>
      <td>order_items</td>
      <td>product_id</td>
      <td>Unique identifier for the product (FK)</td>
    </tr>
    <tr>
      <th>12</th>
      <td>order_items</td>
      <td>is_primary_item</td>
      <td>Binary flag with a value of 1 if it's the prim...</td>
    </tr>
    <tr>
      <th>13</th>
      <td>order_items</td>
      <td>price_usd</td>
      <td>Price of the product</td>
    </tr>
    <tr>
      <th>14</th>
      <td>order_items</td>
      <td>cogs_usd</td>
      <td>Cost of goods sold of the product</td>
    </tr>
    <tr>
      <th>15</th>
      <td>order_item_refunds</td>
      <td>order_item_refund_id</td>
      <td>Unique identifier for each refund (PK)</td>
    </tr>
    <tr>
      <th>16</th>
      <td>order_item_refunds</td>
      <td>created_at</td>
      <td>Timestamp when the refund was issued</td>
    </tr>
    <tr>
      <th>17</th>
      <td>order_item_refunds</td>
      <td>order_item_id</td>
      <td>Unique identifier for the order item that was ...</td>
    </tr>
    <tr>
      <th>18</th>
      <td>order_item_refunds</td>
      <td>order_id</td>
      <td>Unique identifier for the order the refunded i...</td>
    </tr>
    <tr>
      <th>19</th>
      <td>order_item_refunds</td>
      <td>refund_amount_usd</td>
      <td>Refund amount</td>
    </tr>
    <tr>
      <th>20</th>
      <td>products</td>
      <td>product_id</td>
      <td>Unique identifier for the product (PK)</td>
    </tr>
    <tr>
      <th>21</th>
      <td>products</td>
      <td>created_at</td>
      <td>Timestamp for when the product was launched</td>
    </tr>
    <tr>
      <th>22</th>
      <td>products</td>
      <td>product_name</td>
      <td>Name of the product</td>
    </tr>
    <tr>
      <th>23</th>
      <td>website_sessions</td>
      <td>website_session_id</td>
      <td>Unique identifier for the website session (PK)</td>
    </tr>
    <tr>
      <th>24</th>
      <td>website_sessions</td>
      <td>created_at</td>
      <td>Timestamp when the session started</td>
    </tr>
    <tr>
      <th>25</th>
      <td>website_sessions</td>
      <td>user_id</td>
      <td>Unique identifier for the user (FK)</td>
    </tr>
    <tr>
      <th>26</th>
      <td>website_sessions</td>
      <td>is_repeat_session</td>
      <td>Binary flag with a value of 1 if the user has ...</td>
    </tr>
    <tr>
      <th>27</th>
      <td>website_sessions</td>
      <td>utm_source</td>
      <td>UTM source parameter (traffic origin)</td>
    </tr>
    <tr>
      <th>28</th>
      <td>website_sessions</td>
      <td>utm_campaign</td>
      <td>UTM campaign parameter (marketing campaign name)</td>
    </tr>
    <tr>
      <th>29</th>
      <td>website_sessions</td>
      <td>utm_content</td>
      <td>UTM content parameter (ad/content variant)</td>
    </tr>
    <tr>
      <th>30</th>
      <td>website_sessions</td>
      <td>device_type</td>
      <td>Device category (mobile or desktop)</td>
    </tr>
    <tr>
      <th>31</th>
      <td>website_sessions</td>
      <td>http_referer</td>
      <td>URL for the UTM source</td>
    </tr>
    <tr>
      <th>32</th>
      <td>website_pageviews</td>
      <td>website_pageview_id</td>
      <td>Unique identifier for each website pageview (PK)</td>
    </tr>
    <tr>
      <th>33</th>
      <td>website_pageviews</td>
      <td>created_at</td>
      <td>Timestamp for the pageview</td>
    </tr>
    <tr>
      <th>34</th>
      <td>website_pageviews</td>
      <td>website_session_id</td>
      <td>Unique identifier for the website session the ...</td>
    </tr>
    <tr>
      <th>35</th>
      <td>website_pageviews</td>
      <td>pageview_url</td>
      <td>URL path for the pageview</td>
    </tr>
  </tbody>
</table>
</div>



The definition dictionary helps us understand the information stored in the other datasets that will be used in this data exploration. Furthermore, by
having the dictionary prepopulated, it will help eliminate guess work and misinterpretation of information. 

# Products: 


```python
df_products = pd.read_csv('products.csv')
df_products.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>product_id</th>
      <th>created_at</th>
      <th>product_name</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>3/19/2012 8:00</td>
      <td>The Original Mr. Fuzzy</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>1/6/2013 13:00</td>
      <td>The Forever Love Bear</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>12/12/2013 9:00</td>
      <td>The Birthday Sugar Panda</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>2/5/2014 10:00</td>
      <td>The Hudson River Mini bear</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_products.shape
```




    (4, 3)



The products dataset has 3 columns and 4 rows of information to one product itme. The products that Maven Fuzzy Factory sells are the below. 


```python
df_products[['product_id','product_name']]
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>product_id</th>
      <th>product_name</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>The Original Mr. Fuzzy</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>The Forever Love Bear</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>The Birthday Sugar Panda</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>The Hudson River Mini bear</td>
    </tr>
  </tbody>
</table>
</div>



Each product has a product_id. Having this knowledge will help later on the analysis. 

# How does revenue change of over time: 

To analyse the changes of revenue will be analysed using the changes of prices multiplied by number of items ordered and the date stamp of when the 
order was made. 


```python
df_order_mav = pd.read_csv('orders_mav.csv')
df_order_mav.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>order_id</th>
      <th>created_at</th>
      <th>website_session_id</th>
      <th>user_id</th>
      <th>primary_product_id</th>
      <th>items_purchased</th>
      <th>price_usd</th>
      <th>cogs_usd</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>3/19/2012 10:42</td>
      <td>20</td>
      <td>20</td>
      <td>1</td>
      <td>1</td>
      <td>49.99</td>
      <td>19.49</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>3/19/2012 19:27</td>
      <td>104</td>
      <td>104</td>
      <td>1</td>
      <td>1</td>
      <td>49.99</td>
      <td>19.49</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>3/20/2012 6:44</td>
      <td>147</td>
      <td>147</td>
      <td>1</td>
      <td>1</td>
      <td>49.99</td>
      <td>19.49</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>3/20/2012 9:41</td>
      <td>160</td>
      <td>160</td>
      <td>1</td>
      <td>1</td>
      <td>49.99</td>
      <td>19.49</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>3/20/2012 11:28</td>
      <td>177</td>
      <td>177</td>
      <td>1</td>
      <td>1</td>
      <td>49.99</td>
      <td>19.49</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_order_mav.shape
```




    (32313, 8)



The order mav dataset has 8 columns and 32313 rows of information. Before working on the dataset, I need to ensure that there is no missing data. Secondly
I need to seperate the created_at column into created_at_date and created_at_time, for me to analyse the revenue over time using dates. Lastly, I need
to display the information using a line plot, to visually see the changes over time. 


```python
df_order_mav.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 32313 entries, 0 to 32312
    Data columns (total 8 columns):
     #   Column              Non-Null Count  Dtype  
    ---  ------              --------------  -----  
     0   order_id            32313 non-null  int64  
     1   created_at          32313 non-null  object 
     2   website_session_id  32313 non-null  int64  
     3   user_id             32313 non-null  int64  
     4   primary_product_id  32313 non-null  int64  
     5   items_purchased     32313 non-null  int64  
     6   price_usd           32313 non-null  float64
     7   cogs_usd            32313 non-null  float64
    dtypes: float64(2), int64(5), object(1)
    memory usage: 2.0+ MB
    

The above shows that there are no missing values. It also provides us with the dtype of each column. Knowing this is crucial because it helps us 
see that text columns are assigned object types, that numeric columns are assigned integert or float types depending on whether they are continuos
or finite and that date and time are associated with the relevant datetime type. 

### Seperating the created at column into created at date and created at time. 


```python
# Convert created_at to datetime
df_order_mav['created_at'] = pd.to_datetime(
    df_order_mav['created_at'],
    errors='coerce'
)

# Extract date and time
df_order_mav['created_at_date'] = (
    df_order_mav['created_at'].dt.normalize()
)

df_order_mav['created_at_time'] = (
    df_order_mav['created_at'].dt.time
)

```


```python
df_order_mav['revenue'] = (df_order_mav['price_usd'] * df_order_mav['items_purchased'])

daily_revenue = (df_order_mav.groupby('created_at_date', as_index = False)['revenue'].sum())
```


```python
import matplotlib.dates as mdates
```


```python
# Sort by date
daily_revenue = daily_revenue.sort_values('created_at_date')

# Calculate 7-day moving average
daily_revenue['revenue_7day_avg'] = (
    daily_revenue['revenue']
    .rolling(window=7, min_periods=1)
    .mean()
)

# Create figure
plt.figure(figsize=(14, 6))

# Daily revenue
sns.lineplot(
    data=daily_revenue,
    x='created_at_date',
    y='revenue',
    color='#BA68C8',
    alpha=0.5,
    label='Daily Revenue'
)

# Moving average
sns.lineplot(
    data=daily_revenue,
    x='created_at_date',
    y='revenue_7day_avg',
    color='#7B1FA2',
    linewidth=2.5,
    label='7-Day Moving Average'
)

plt.title('Daily Revenue Trends Over Time', fontsize=15)
plt.xlabel('Date')
plt.ylabel('Revenue (USD)')

plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter('%b %Y')
)

plt.xticks(rotation=45)
plt.grid(alpha=0.2)
plt.legend()

plt.tight_layout()
plt.show()

```


    
![png](output_29_0.png)
    


The line chart illustrates a consistent upward trend in daily revenue over time, with noticeable year-on-year growth. Revenue tends to increase significantly towards the end of each year, with particularly pronounced spikes occurring between September of the preceding year and January of the following year. These seasonal fluctuations could be attributed to increased consumer spending during major promotional shopping events, such as Black Friday, which typically takes place in November.

Overall, the upward revenue trend suggests positive business performance. However, several factors could be contributing to this growth. One possibility is an increase in consumer demand, resulting in higher sales volumes. Alternatively, revenue growth could be driven by increases in product prices, potentially influenced by inflation and rising production or procurement costs.

It is therefore important to determine whether this revenue growth is translating into improved profitability. Since the dataset contains both revenue and Cost of Goods Sold (cogs_usd), I will calculate gross profit by subtracting COGS from revenue and visualise its trend over time using a line chart. This analysis will help establish whether increasing revenue is accompanied by corresponding growth in gross profit or whether rising costs are potentially limiting profitability


```python
df_order_mav['profit'] = (df_order_mav['revenue'] - df_order_mav['cogs_usd'])

daily_profit = (df_order_mav.groupby('created_at_date')['profit'].sum().reset_index())
```


```python
# Calculate 7-day moving average
daily_profit['profit_7day_avg'] = (
    daily_profit['profit']
    .rolling(window=7, min_periods=1)
    .mean()
)

# Create plot
plt.figure(figsize=(14, 6))

sns.lineplot(
    data=daily_profit,
    x='created_at_date',
    y='profit',
    color='#CE93D8',
    alpha=0.5,
    label='Daily Profit'
)

sns.lineplot(
    data=daily_profit,
    x='created_at_date',
    y='profit_7day_avg',
    color='#7B1FA2',
    linewidth=2.5,
    label='7-Day Moving Average'
)

plt.title('Daily Profit Trends Over Time', fontsize=15)
plt.xlabel('Date')
plt.ylabel('Gross Profit (USD)')

plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter('%b %Y')
)

plt.xticks(rotation=45)
plt.grid(alpha=0.2)
plt.legend()

plt.tight_layout()
plt.show()
```


    
![png](output_32_0.png)
    


Profit is hire, indicating that the revenues of Maven Fuzzy Factory is increasing over time. 

# Which product generates the highest sales: 

Mapping the product item name with the product id to make comparison between the different product itmes.


```python
product_id_maps = {
    1: 'The Original Mr.Fuzzy',
    2: 'The Forever Lover Bear',
    3: 'The Birthday Sugar Panda',
    4: 'The Hudson River Mini Bear'
}
```


```python
df_order_mav['product_name'] = (df_order_mav['primary_product_id'].map(product_id_maps))

df_order_mav['revenue'] = (df_order_mav['items_purchased'] * df_order_mav['price_usd'])
```


```python
from matplotlib.ticker import FuncFormatter

# Group and sort total revenue by product
grouped_total_sale = (
    df_order_mav.groupby('primary_product_id')['revenue']
    .sum()
    .reset_index()
    .sort_values(by='revenue', ascending=False)
)

# Create bar plot
plt.figure(figsize=(14, 6))

ax = sns.barplot(
    data=grouped_total_sale,
    x='primary_product_id',
    y='revenue',
    color=plt.cm.plasma(0.2)
)

# Format Y-axis in thousands
ax.yaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f'{x/1000:,.0f}K')
)

# Add revenue labels above bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.0f', padding=3)

# Titles and labels
plt.title(
    'Total Revenue Generated by Product',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Product Name')
plt.ylabel('Total Revenue (USD)')
plt.xticks(rotation=30, ha='right')

plt.tight_layout()
plt.show()
```


    
![png](output_38_0.png)
    



```python
df_order_mav['revenue'].sum()
```




    np.float64(2626811.5100000002)



Maven Fuzzy Factory generates a total of $2 626 811.51. Revenue is made up of the below: 


```python
print(grouped_total_sale)
```

       primary_product_id     revenue
    0                   1  1934516.68
    1                   2   400817.60
    2                   3   267940.45
    3                   4    23536.78
    

Therefore The Original Mr.Fuzzy generates the highest sales revenue for Maven's Factory. 

# Which marketing channels attract the most website session: 


```python
df_website_session = pd.read_csv('website_sessions.csv')
df_website_session.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>website_session_id</th>
      <th>created_at</th>
      <th>user_id</th>
      <th>is_repeat_session</th>
      <th>utm_source</th>
      <th>utm_campaign</th>
      <th>utm_content</th>
      <th>device_type</th>
      <th>http_referer</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>3/19/2012 8:04</td>
      <td>1</td>
      <td>0</td>
      <td>gsearch</td>
      <td>nonbrand</td>
      <td>g_ad_1</td>
      <td>mobile</td>
      <td>https://www.gsearch.com</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>3/19/2012 8:16</td>
      <td>2</td>
      <td>0</td>
      <td>gsearch</td>
      <td>nonbrand</td>
      <td>g_ad_1</td>
      <td>desktop</td>
      <td>https://www.gsearch.com</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>3/19/2012 8:26</td>
      <td>3</td>
      <td>0</td>
      <td>gsearch</td>
      <td>nonbrand</td>
      <td>g_ad_1</td>
      <td>desktop</td>
      <td>https://www.gsearch.com</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>3/19/2012 8:37</td>
      <td>4</td>
      <td>0</td>
      <td>gsearch</td>
      <td>nonbrand</td>
      <td>g_ad_1</td>
      <td>desktop</td>
      <td>https://www.gsearch.com</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>3/19/2012 9:00</td>
      <td>5</td>
      <td>0</td>
      <td>gsearch</td>
      <td>nonbrand</td>
      <td>g_ad_1</td>
      <td>mobile</td>
      <td>https://www.gsearch.com</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_website_session.shape
```




    (472871, 9)




```python
df_website_session.isnull().sum()
```




    website_session_id        0
    created_at                0
    user_id                   0
    is_repeat_session         0
    utm_source            83328
    utm_campaign          83328
    utm_content           83328
    device_type               0
    http_referer          39917
    dtype: int64



The utm source, campaign and content all have 83 328 rows of missing data and http referer has 39 917 rows of missing data. As this is less than 20% 
of missing data we cannot get more information on the missing data. I will remove the missing rows. 


```python
df_website_session_clean = df_website_session.dropna()
```


```python
df_website_session_clean.duplicated().sum()
```




    np.int64(0)




```python
missingno.matrix(df_website_session_clean, figsize =(14,6))
```




    <Axes: >




    
![png](output_50_1.png)
    


The new cleaned dataframe only has 389 543 rows of data with no duplicates. 


```python
df_website_session_clean['utm_campaign'].unique()
```




    array(['nonbrand', 'brand', 'pilot', 'desktop_targeted'], dtype=object)



There are 4 marketing campaigns that are used to generate website traffick:
* nonbrand
* brand
* pilot
* desktop targeted


```python
# Group campaigns by unique website sessions
campaign_sessions = (df_website_session_clean.groupby('utm_campaign', dropna=False)['website_session_id'].nunique().reset_index(name='total_sessions'))

# Sort from highest to lowest
campaign_sessions = campaign_sessions.sort_values(by='total_sessions',ascending=False)

print(campaign_sessions)
```

           utm_campaign  total_sessions
    2          nonbrand          337615
    0             brand           41243
    1  desktop_targeted            5590
    3             pilot            5095
    


```python
campaign_sessions.sum()
```




    utm_campaign      nonbrandbranddesktop_targetedpilot
    total_sessions                                389543
    dtype: object




```python
(337615/389543)*100
```




    86.66950760249831



The analysis reveals that the Nonbrand marketing campaign is the dominant source of website traffic, generating 337,615 sessions, representing approximately 86.67% of the total 389,543 website sessions. This suggests a strong reliance on the Nonbrand campaign for attracting website visitors. However, further analysis of conversion rates, revenue, and profitability is necessary to determine whether this high traffic volume translates into actual business value.

# The difference between mobile and website session traffic:


```python
# Make a copy of your cleaned dataset
df = df_website_session_clean.copy()

# Convert created_at into datetime
df['created_at'] = pd.to_datetime(
    df['created_at'],
    errors='coerce'
)

# Extract date
df['date'] = df['created_at'].dt.date

# Check results
print(df[['created_at', 'date', 'device_type']].head())
```

               created_at        date device_type
    0 2012-03-19 08:04:00  2012-03-19      mobile
    1 2012-03-19 08:16:00  2012-03-19     desktop
    2 2012-03-19 08:26:00  2012-03-19     desktop
    3 2012-03-19 08:37:00  2012-03-19     desktop
    4 2012-03-19 09:00:00  2012-03-19      mobile
    


```python
# Daily website sessions by device
daily_sessions = (
    df.groupby(['date', 'device_type'])['website_session_id']
    .nunique()
    .reset_index(name='sessions')
)

# Total sessions by device
summary = (
    df.groupby('device_type')['website_session_id']
    .nunique()
    .reset_index(name='total_sessions')
)

# Percentage of sessions by device
summary['percentage'] = (
    summary['total_sessions'] /
    summary['total_sessions'].sum() * 100
)

# Marketing campaign sessions by device
campaign_sessions = (
    df.groupby(['utm_campaign', 'device_type'])['website_session_id']
    .nunique()
    .reset_index(name='sessions')
)
```


```python
# Set theme
sns.set_theme(style="whitegrid")

# Purple colour palette
purple_palette = sns.color_palette("plasma", 5)

# Create dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 6))

fig.suptitle(
    "Website Traffic Analysis: Mobile vs Desktop",
    fontsize=18,
    fontweight="bold",
    y=1.02
)

# 1. DAILY WEBSITE TRAFFIC
sns.lineplot(
    data=daily_sessions,
    x='date',
    y='sessions',
    hue='device_type',
    palette='plasma',
    ax=axes[0, 0]
)

axes[0, 0].set_title("Daily Website Sessions")
axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Number of Sessions")
axes[0, 0].tick_params(axis='x', rotation=45)


# 2. TOTAL WEBSITE SESSIONS BY DEVICE
sns.barplot(
    data=summary,
    x='device_type',
    y='total_sessions',
    color='#7B1FA2',
    ax=axes[0, 1]
)

axes[0, 1].set_title("Total Sessions by Device")
axes[0, 1].set_xlabel("Device Type")
axes[0, 1].set_ylabel("Total Sessions")


# 3. PERCENTAGE OF WEBSITE TRAFFIC
sns.barplot(
    data=summary,
    x='device_type',
    y='percentage',
    color='#9C27B0',
    ax=axes[1, 0]
)

axes[1, 0].set_title("Website Traffic Share by Device")
axes[1, 0].set_xlabel("Device Type")
axes[1, 0].set_ylabel("Percentage (%)")


# 4. MARKETING CAMPAIGNS BY DEVICE
sns.barplot(
    data=campaign_sessions,
    x='utm_campaign',
    y='sessions',
    hue='device_type',
    palette='plasma',
    ax=axes[1, 1]
)

axes[1, 1].set_title("Marketing Campaign Sessions by Device")
axes[1, 1].set_xlabel("Marketing Campaign")
axes[1, 1].set_ylabel("Number of Sessions")
axes[1, 1].tick_params(axis='x', rotation=45)

# Adjust layout
plt.tight_layout()

# Display dashboard
plt.show()
```


    
![png](output_61_0.png)
    


**What the dashboard seeks to illustrate:**
The dashboard provides a comparative analysis of website traffic generated by mobile and desktop devices. It examines daily website session trends, 
total sessions, traffic distribution percentages, and the contribution of marketing campaigns across both device types. 

**The Findings:**
The findings indicate that desktop devices generate a higher volume of website sessions compared to mobile devices,suggesting that users access the 
Maven website more frequently through desktop browsers.Several factors could contribute to the lower mobile traffic, including potential differences
in website responsiveness, navigation, and overall mobile user experience. However, further investigation is required to determine the underlying
causes.

**Suggestions:**
It is recommended that Maven evaluates and optimises its website for mobile devices to improve accessibility, responsiveness, and ease of navigation. 
Additionally, Maven could explore developing a dedicated mobile application to provide users with a more convenient and user-friendly shopping 
experience, potentially increasing mobile engagement and website traffic.

# Are there notificable differences between new and returning website session: 


```python
df_website_session['is_repeat_session'].unique()
```




    array([0, 1])



The is_repeat_session column contains two distinct values: 0 and 1, representing a binary variable. Based on standard Boolean conventions, 0 indicates No (False), meaning the website session is not a repeat session, while 1 indicates Yes (True), meaning it is a repeat session. This classification allows for further analysis of first-time versus repeat website sessions, providing insights into visitor engagement and returning user behaviour.


```python
# Map repeat session values to readable labels
df_website_session_clean['session_type'] = (
    df_website_session_clean['is_repeat_session'].map({
        0: 'Non-Repeat',
        1: 'Repeat'
    })
)

# Count sessions
session_summary = (
    df_website_session_clean.groupby('session_type')['website_session_id']
    .nunique()
    .reset_index(name='total_sessions')
)

# Calculate percentages
session_summary['percentage'] = (
    session_summary['total_sessions'] /
    session_summary['total_sessions'].sum() * 100
)

print(session_summary)

```

      session_type  total_sessions  percentage
    0   Non-Repeat          363319   93.268009
    1       Repeat           26224    6.731991
    

The analysis reveals that non-repeat website sessions significantly outnumber repeat sessions, indicating that most recorded website visits 
are classified as first-time sessions. This suggests that Maven's marketing campaigns may be contributing positively to attracting new visitors. 
However, the relatively low proportion of repeat sessions raises questions about the website's ability to encourage returning visitors. 
Several factors could contribute to this pattern, including potential challenges with website navigation, user interface design, overall user 
experience, or undetected technical issues.It is recommended that Maven conducts a comprehensive website usability assessment, 
focusing on navigation, mobile responsiveness, page performance, and potential technical errors. Additionally, further analysis of customer behaviour,
conversion rates, and repeat-visit patterns could help identify the underlying causes and support strategies to improve customer engagement and 
retention.

# What proportion of website sessions results in orders:


```python
# Get all unique website sessions
sessions = df_website_session_clean[
    ['website_session_id']
].dropna().drop_duplicates()

# Identify sessions with purchases
purchased_sessions = (
    df_order_mav.loc[
        df_order_mav['items_purchased'] > 0,
        'website_session_id'
    ]
    .dropna()
    .drop_duplicates()
)

# Identify whether each website session resulted in a purchase
sessions['purchased'] = (
    sessions['website_session_id'].isin(purchased_sessions)
)

# Count sessions
converted = sessions['purchased'].sum()
not_converted = len(sessions) - converted

# Calculate conversion rate
conversion_rate = (
    converted / len(sessions) * 100
    if len(sessions) > 0 else 0
)

print(f'Total Website Sessions: {len(sessions):,}')
print(f'Sessions With Purchases: {converted:,}')
print(f'Sessions Without Purchases: {not_converted:,}')
print(f'Conversion Rate: {conversion_rate:.2f}%')
```

    Total Website Sessions: 389,543
    Sessions With Purchases: 26,195
    Sessions Without Purchases: 363,348
    Conversion Rate: 6.72%
    


```python
# Prepare chart values
values = [converted, not_converted]

labels = ['Purchased', 'No Purchase']

# Plasma purple colours
colors = [
    plt.cm.plasma(0.2),
    plt.cm.plasma(0.75)
]

# Create chart
fig, ax = plt.subplots(figsize=(14, 6))

if sum(values) > 0:
    ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.8,
        wedgeprops={
            'width': 0.35,
            'edgecolor': 'white'
        }
    )

    # Display conversion rate in centre
    ax.text(
        0, 0,
        f'{conversion_rate:.2f}%\nConversion Rate',
        ha='center',
        va='center',
        fontsize=15,
        fontweight='bold'
    )
else:
    ax.text(0, 0, 'No sessions available',
            ha='center', va='center')

plt.title(
    'Website Sessions: Purchase Conversion Rate',
    fontsize=15,
    fontweight='bold'
)

plt.tight_layout()
plt.show()
```


    
![png](output_70_0.png)
    


The analysis reveals a website session conversion rate of 6.72%, indicating that only a small proportion of website sessions result in purchases, while the remaining 93.28% do not generate a recorded purchase. This finding, combined with the high volume of non-repeat sessions, suggests that although Maven's marketing campaigns may be effective in attracting website visitors, there could be opportunities to improve customer engagement and conversion. Several factors could contribute to the relatively low conversion rate, including website usability challenges, product pricing, customer purchasing preferences, or difficulties navigating the purchasing process. It is recommended that Maven investigates customer behaviour, website performance, and potential barriers within the purchasing journey to identify opportunities for improving conversion rates and encouraging repeat visits.

# Which products have the highest refund activity: 


```python
df_refunds = pd.read_csv('order_item_refunds.csv')
df_refunds.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>order_item_refund_id</th>
      <th>created_at</th>
      <th>order_item_id</th>
      <th>order_id</th>
      <th>refund_amount_usd</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>4/6/2012 11:32</td>
      <td>57</td>
      <td>57</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>4/13/2012 1:09</td>
      <td>74</td>
      <td>74</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>4/15/2012 7:03</td>
      <td>71</td>
      <td>71</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>4/17/2012 20:00</td>
      <td>118</td>
      <td>118</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>4/22/2012 20:53</td>
      <td>116</td>
      <td>116</td>
      <td>49.99</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_refunds.shape
```




    (1731, 5)




```python
df_refunds.isnull().sum()
```




    order_item_refund_id    0
    created_at              0
    order_item_id           0
    order_id                0
    refund_amount_usd       0
    dtype: int64




```python
df_refunds.duplicated().sum()
```




    np.int64(0)



The order item refund dataset has 5 columns and 1731 rows of information. There is no missing information or duplicated items. 


```python
df_refunds.groupby('order_item_id').agg(
    return_count=('order_item_refund_id', 'count'),
    total_refund_amount_usd=('refund_amount_usd', 'sum')
).sort_values('return_count', ascending=False).head(10)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>return_count</th>
      <th>total_refund_amount_usd</th>
    </tr>
    <tr>
      <th>order_item_id</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>57</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23446</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23536</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23526</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23524</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23521</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23513</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23511</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23500</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
    <tr>
      <th>23469</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_refunds.groupby('order_item_id').agg(
    return_count=('order_item_refund_id', 'count'),
    total_refund_amount_usd=('refund_amount_usd', 'sum')
).sort_values('return_count', ascending=False).head(1)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>return_count</th>
      <th>total_refund_amount_usd</th>
    </tr>
    <tr>
      <th>order_item_id</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>57</th>
      <td>1</td>
      <td>49.99</td>
    </tr>
  </tbody>
</table>
</div>



The most returned item is order_item_id 57. 

# Recommendation and Conclusion: 

The analysis of Maven Fuzzy Factory reveals consistent revenue growth, particularly during seasonal promotional periods, with the nonbrand marketing campaign generating the highest website traffic. Desktop users account for more website sessions than mobile users, while non-repeat sessions significantly outnumber repeat sessions, suggesting opportunities to improve customer engagement and retention. Despite attracting substantial traffic, the website records a 6.72% conversion rate, indicating potential to increase sales through improved website usability, mobile responsiveness, and checkout processes. To strengthen overall business performance, Maven should focus on converting website traffic into profitable sales, evaluating marketing campaigns based on conversions rather than traffic alone, monitoring gross profit margins, and analysing product performance and return rates. These improvements could support sustainable revenue growth, stronger customer retention, and better-informed business decisions.


```python

```
