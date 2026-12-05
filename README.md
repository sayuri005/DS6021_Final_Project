# DS 6021: Final Project 

### Overview
This project works through the credit loan default dataset found on kaggle (https://www.kaggle.com/datasets/nikhil1e9/loan-default) and implements both supervised and unsupervised models to determine if an individual will default on their loans. The final project is a published application presenting the models findings as well as a final presentation. 

### Accessing Deliverables

The Final_Submission folder contains all the deliverables for the project.

The csv file named "Loan_default.csv" is the original raw dataset. 

The csv file names "Loan_default_cleaned.csv" is the cleaned dataset. 

project_code.ipynb contains all the code for the project (except for the dashboard app code) including the code used to transform the raw data into the cleaned datatset. The notebook contains labels and comments that details what models are being created within the notebook. 
The loan_dashboard folder contains the code and documents that were created to build the app. 

The pdf named "DS6021_FinalProject" is presentation slide.

The pdf named "AI Disclosure" is the document describing how generative AI was used for this project. Additionally, the class colab (including the labs) code was used to create the contents within the project notebook. 

The app was done using Streamlit. 
Link to access the app: https://ds6021finalproject-ejryybgapp8cfdljvqutnjb.streamlit.app/   
For the dashboard using Streamlit app, only 1000 data entries were used to avoid crashing the app.  
If a user wants all the entries for the dashboard, you must download the project code and create an account on Streamlit. Then run Streamlit locally on your device. Follow these steps to run a dashboard with all entries: 
- Uncomment the 'from' statement in all the pages (Explore_Data.py - 6_Hierarchical_Clustering.py) that contains the load_data argument.  
- Comment out the second 'from' statement in all the pages (Explore_Data.py - 6_Hierarchical_Clustering.py) that contains the load_sample.
- Uncomment the 'df = '  assignment variable that uses load_data.
- Comment out the 'df = ' that uses load_sample.
You should then be able to run the Streamlit app locally. 

All intermediary work (not final submission) is in the Other folder. 

### Other Notes 
Elements within the dashboard are not all reflected in our code notebook as some user input choices and exploratory data elements were only generated for the purpose of the dashboard. Additionally, the KNN model shown in the presentation slides is not exactly the same as the one in the dashboard:

- **Slides:** tuned with cross-validation on the full dataset (255K+ observations). The best model was K = 1 (Euclidean distance, uniform votes).
- **Dashboard:** KNN is slow to run on the full dataset, so the app runs on a random sample of 5,000 rows to load quickly. On this sample, cross-validation picks K = 3. We set a random seed (42) to ensure that we replicate the same representative sample each time it is run
- **Why they differ:** on the full dataset, the CV balanced classification errors for K = 1 and K = 3 were very close (0.4557 vs. 0.4589), so which K wins depends on the rows in the data. We believe the difference is sampling noise, not a real difference in the models.

The results in the slides (full dataset) are our final reported results. The metrics in the dashboard may differ slightly from the slides because of the sample.

### Contributors
Somaya Ahmadi  
Corrine Bresky  
Kaitlyn McFadden  
Sayuri Nagai  
Nazifa Rahman  
