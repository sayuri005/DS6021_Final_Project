# DS 6021: Final Project 

### Overview
This project works through the credit loan default dataset found on kaggle (https://www.kaggle.com/datasets/nikhil1e9/loan-default) and implements both supervised and unsupervised models to determine if an individual will default on their loans. The final project is a published application presenting the models findings as well as a final presentation. 

### Accessing Deliverables

The Final_Submission folder contains all the deliverables for the project.

The csv file named "Loan_default.csv" is the original raw dataset. 

The csv file names "Loan_default_cleaned.csv" is the cleaned dataset. 

project_code.ipynb contains all the code for the project (except for the dashboard app code) including the code used to transform the raw data into the cleaned datatset. The notebook contains labels and comments that details what models are being created within the notebook. 
The loan_dashboard folder contains the code and documents that were created to build the app. 

The pdf named "DS6021_FinalProject.pdf" is the presentation slide.

The pdf named "DS6021_FinalProject_AIUsage.pdf" is the document describing how generative AI was used for this project. Additionally, the class colab (including the labs) code was used to create the contents within the project notebook. 

The app was done using Streamlit. 
Link to access the app: https://ds6021finalproject-ejryybgapp8cfdljvqutnjb.streamlit.app/   
For the dashboard using Streamlit app, only 1000 data entries were used to avoid crashing the app. Using entire dataset and larger samples were attempted.   
<b>Disclaimer</b>   
If you click on the link to access the app, the public app may not work. While testing the app, in the rare case that too many users at the same time accessed the page, a server or memory issue would occur despite creating the dashboard with a smaller sample. If this happens, please follow the instructions below to run the dashboard locally with the original code (using df=load_sampe()) or with the all the  entries (df=load_data()).

**Written by Claude: 
To run the dashboard on all 255,347 loans, run it locally:

1. Download the project code and install the packages: `pip install -r requirements.txt`
2. In every file in `pages/` (`1_Explore_Data.py` through `6_Hierarchical_Clustering.py`):
   - Uncomment the `from utils import ...` line that contains `load_data`.
   - Comment out the `from utils import ...` line that contains `load_sample`.
   - Uncomment `df = load_data()`.
   - Comment out `df = load_sample()`.
3. Start the app from the `loan_dashboard` folder: `streamlit run Home.py`

Note: KNN is capped at 5,000 rows and Hierarchical Clustering at 5,000 borrowers even with the
full data, because both compare every pair of rows. K-Means takes about 35 seconds to load
with all rows.
**

All intermediary work (not final submission) is in the Other folder. 

### Other Notes 
Elements within the dashboard are not all reflected in our code notebook as some user input choices and exploratory data elements were only generated for the purpose of the dashboard.

The results of the other models in the dashboard also differ from the ones that was done in the notebook. This is again due to the memory capacity within the dashboard. However, results of the models from the notebook can be reflected in the dashboard if the entire dataset is used to run it. The 1000 dashboard sample is tested within the notebook for linear model and hiearchical clustering to ensure alignment between the notebook and dashboard. 

Additionally, we further note that the KNN model shown in the presentation slides is not exactly the same as the one in the dashboard, because they were tuned on different random samples:
- Slides: KNN is slow to run on the full dataset (255K+ observations), so the model in the slides was tuned with cross-validation on a random sample of 1,000 rows. The best model was K = 1 (Manhattan distance, uniform votes).
- Dashboard: the app also uses a random sample but it is a different one. Its default size is 5,000 rows and users can choose as low as 250. We set a random seed of '42' so the dashboard uses the same sample each time. On the default 5,000-row sample, cross-validation picks K = 3.
- Why they differ: KNN is sensitive to which rows are in the sample, so different samples can select different values of K. In our earlier run on the full dataset, the CV balanced classification errors for K = 1 and K = 3 were very close (0.4557 vs. 0.4589), and a 5,000-row sample picked K = 3. We believe these differences are sampling noise, not real differences between the models. The metrics in the dashboard may differ slightly from the slides, which are our final reported results.

- Note on metrics: the slides plot CV balanced accuracy (higher is better), while the dashboard plots CV balanced classification error (lower is better). They are the same measure: balanced error = 1 − balanced accuracy.

The results in the slides (full dataset) are our final reported results. The metrics in the dashboard may differ slightly from the slides because of the sample.

### Contributors
Somaya Ahmadi  
Corrine Bresky  
Kaitlyn McFadden  
Sayuri Nagai  
Nazifa Rahman  
