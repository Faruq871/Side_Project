# UCI Data Projects

A collection of machine learning and data analysis projects built using datasets from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/).
Each dataset is developed as an independent Python project with a consistent repository structure, an interactive command-line interface, and implementations suited to its data characteristics and analytical objectives.

## Project Components

Depending on the dataset and its characteristics, projects may include:

1. Data Inspection and Cleaning : Examination of data types, missing values, duplicate records, distributions, and inconsistencies.
2. Exploratory Data Analysis : Statistical summaries, feature distributions, correlations, and relationships between variables.
3. Data Visualization : Charts and plots designed to examine relevant patterns and characteristics.
4. Feature Engineering : Feature transformation, encoding, selection, and construction when analytically justified.
5. Machine Learning : Implementation of suitable algorithms for classification, regression, clustering, or other relevant tasks.
6. Model Evaluation : Evaluation using appropriate metrics, validation strategies, and comparisons between models.
7. Result Export : Saving processed datasets, visualizations, model evaluation results, predictions, and trained models.

Not every project implements every component. Methods are selected according to the dataset and its analytical objectives.

## Dataset Sources

All original datasets are obtained from the UCI Machine Learning Repository.

[UCI Machine Learning Repository](https://archive.ics.uci.edu/)

Datasets are retrieved programmatically using `ucimlrepo` whenever supported. Local CSV and Excel files are also supported where applicable. The original UCI dataset ID is retained for each project.

## Dataset Scripts

| Dataset | Script | Analysis Type | Target |
| --- | --- | --- | --- |
| Abalone | [`scripts/Abalone/`](scripts/Abalone/) | Regression (ML + DL) | `Rings` |
| Annealing | [`scripts/Annealing/`](scripts/Annealing/) | Classification (ML + DL) | `class` |
| Audiology (Standardized) | [`scripts/Audiology_Standardized/`](scripts/Audiology_Standardized/) | Classification (ML + DL) | `class` |
| Auto MPG | [`scripts/Auto_MPG/`](scripts/Auto_MPG/) | Regression (ML + DL) | `mpg` |
| Automobile | [`scripts/Automobile/`](scripts/Automobile/) | Classification (ML + DL) | `symboling` |
| Balance Scale | [`scripts/Balance_Scale/`](scripts/Balance_Scale/) | Classification (ML + DL) | `class` |
| Balloons | [`scripts/Balloons/`](scripts/Balloons/) | Classification (ML + DL) | `inflated` |
| Breast Cancer | [`scripts/Breast_Cancer/`](scripts/Breast_Cancer/) | Classification (ML + DL) | `Class` |
| Breast Cancer Wisconsin (Original) | [`scripts/Breast_Cancer_Wisconsin_Original/`](scripts/Breast_Cancer_Wisconsin_Original/) | Classification (ML + DL) | `Class` |
| Breast Cancer Wisconsin (Prognostic) | [`scripts/Breast_Cancer_Wisconsin_Prognostic/`](scripts/Breast_Cancer_Wisconsin_Prognostic/) | Classification (ML + DL) | `Outcome` |
| Breast Cancer Wisconsin (Diagnostic) | [`scripts/Breast_Cancer_Wisconsin_Diagnostic/`](scripts/Breast_Cancer_Wisconsin_Diagnostic/) | Classification (ML + DL) | `Diagnosis` |
| Pittsburgh Bridges | [`scripts/Pittsburgh_Bridges/`](scripts/Pittsburgh_Bridges/) | Classification (ML + DL) | `TYPE` |
| Car Evaluation | [`scripts/Car_Evaluation/`](scripts/Car_Evaluation/) | Classification (ML + DL) | `class` |
| Chess (King-Rook vs. King-Pawn) | [`scripts/Chess_King_Rook_vs_King_Pawn/`](scripts/Chess_King_Rook_vs_King_Pawn/) | Classification (ML + DL) | `wtoeg` |
| Credit Approval | [`scripts/Credit_Approval/`](scripts/Credit_Approval/) | Classification (ML + DL) | `A16` |
| Japanese Credit Screening | [`scripts/Japanese_Credit_Screening/`](scripts/Japanese_Credit_Screening/) | Classification (ML + DL) | `A16` |
| Computer Hardware | [`scripts/Computer_Hardware/`](scripts/Computer_Hardware/) | Regression (ML + DL) | `ERP` |
| Contraceptive Method Choice | [`scripts/Contraceptive_Method_Choice/`](scripts/Contraceptive_Method_Choice/) | Classification (ML + DL) | `contraceptive_method` |
| Cylinder Bands | [`scripts/Cylinder_Bands/`](scripts/Cylinder_Bands/) | Classification (ML + DL) | `band type` |
| Dermatology | [`scripts/Dermatology/`](scripts/Dermatology/) | Classification (ML + DL) | `class` |
| Ecoli | [`scripts/Ecoli/`](scripts/Ecoli/) | Classification (ML + DL) | `class` |
| Flags | [`scripts/Flags/`](scripts/Flags/) | Classification (ML + DL) | `religion` |
| Glass Identification | [`scripts/Glass_Identification/`](scripts/Glass_Identification/) | Classification (ML + DL) | `Type_of_glass` |
| Haberman's Survival | [`scripts/Haberman_s_Survival/`](scripts/Haberman_s_Survival/) | Classification (ML + DL) | `survival_status` |
| Hayes-Roth | [`scripts/Hayes_Roth/`](scripts/Hayes_Roth/) | Classification (ML + DL) | `class` |
| Heart Disease | [`scripts/Heart_Disease/`](scripts/Heart_Disease/) | Classification (ML + DL) | `num` |
| Hepatitis | [`scripts/Hepatitis/`](scripts/Hepatitis/) | Classification (ML + DL) | `Class` |
| Horse Colic | [`scripts/Horse_Colic/`](scripts/Horse_Colic/) | Classification (ML + DL) | `outcome` |
| Image Segmentation | [`scripts/Image_Segmentation/`](scripts/Image_Segmentation/) | Classification (ML + DL) | `class` |
| Ionosphere | [`scripts/Ionosphere/`](scripts/Ionosphere/) | Classification (ML + DL) | `Class` |
| Iris | [`scripts/Iris/`](scripts/Iris/) | Classification (ML + DL) | `class` |
| Lenses | [`scripts/Lenses/`](scripts/Lenses/) | Classification (ML + DL) | `class` |
| Liver Disorders | [`scripts/Liver_Disorders/`](scripts/Liver_Disorders/) | Classification (ML + DL) | `selector` |
| Lung Cancer | [`scripts/Lung_Cancer/`](scripts/Lung_Cancer/) | Classification (ML + DL) | `class` |
| Lymphography | [`scripts/Lymphography/`](scripts/Lymphography/) | Classification (ML + DL) | `class` |
| MONK's Problems | [`scripts/MONK_s_Problems/`](scripts/MONK_s_Problems/) | Classification (ML + DL) | `class` |
| Page Blocks Classification | [`scripts/Page_Blocks_Classification/`](scripts/Page_Blocks_Classification/) | Classification (ML + DL) | `class` |
| Post-Operative Patient | [`scripts/Post_Operative_Patient/`](scripts/Post_Operative_Patient/) | Classification (ML + DL) | `ADM-DECS` |
| Primary Tumor | [`scripts/Primary_Tumor/`](scripts/Primary_Tumor/) | Classification (ML + DL) | `class` |
| Servo | [`scripts/Servo/`](scripts/Servo/) | Regression (ML + DL) | `class` |
| Shuttle Landing Control | [`scripts/Shuttle_Landing_Control/`](scripts/Shuttle_Landing_Control/) | Classification (ML + DL) | `Class` |
| Solar Flare | [`scripts/Solar_Flare/`](scripts/Solar_Flare/) | Classification (ML + DL) | `c-class` |
| Soybean (Large) | [`scripts/Soybean_Large/`](scripts/Soybean_Large/) | Classification (ML + DL) | `class` |
| Soybean (Small) | [`scripts/Soybean_Small/`](scripts/Soybean_Small/) | Classification (ML + DL) | `class` |
| Challenger USA Space Shuttle O-Ring | [`scripts/Challenger_USA_Space_Shuttle_O_Ring/`](scripts/Challenger_USA_Space_Shuttle_O_Ring/) | Classification (ML + DL) | `num_thermal_distress` |
| SPECT Heart | [`scripts/SPECT_Heart/`](scripts/SPECT_Heart/) | Classification (ML + DL) | `OVERALL_DIAGNOSIS` |
| SPECTF Heart | [`scripts/SPECTF_Heart/`](scripts/SPECTF_Heart/) | Classification (ML + DL) | `diagnosis` |
| Tic-Tac-Toe Endgame | [`scripts/Tic_Tac_Toe_Endgame/`](scripts/Tic_Tac_Toe_Endgame/) | Classification (ML + DL) | `class` |
| Congressional Voting Records | [`scripts/Congressional_Voting_Records/`](scripts/Congressional_Voting_Records/) | Classification (ML + DL) | `Class` |
| Wine | [`scripts/Wine/`](scripts/Wine/) | Classification (ML + DL) | `class` |
| Yeast | [`scripts/Yeast/`](scripts/Yeast/) | Classification (ML + DL) | `localization_site` |
| Zoo | [`scripts/Zoo/`](scripts/Zoo/) | Classification (ML + DL) | `type` |
| Statlog (Australian Credit Approval) | [`scripts/Statlog_Australian_Credit_Approval/`](scripts/Statlog_Australian_Credit_Approval/) | Classification (ML + DL) | `A15` |
| Statlog (German Credit Data) | [`scripts/Statlog_German_Credit_Data/`](scripts/Statlog_German_Credit_Data/) | Classification (ML + DL) | `class` |
| Statlog (Heart) | [`scripts/Statlog_Heart/`](scripts/Statlog_Heart/) | Classification (ML + DL) | `heart-disease` |
| Statlog (Vehicle Silhouettes) | [`scripts/Statlog_Vehicle_Silhouettes/`](scripts/Statlog_Vehicle_Silhouettes/) | Classification (ML + DL) | `class` |
| Connectionist Bench (Sonar, Mines vs. Rocks) | [`scripts/Connectionist_Bench_Sonar_Mines_vs_Rocks/`](scripts/Connectionist_Bench_Sonar_Mines_vs_Rocks/) | Classification (ML + DL) | `class` |
| Cloud | [`scripts/Cloud/`](scripts/Cloud/) | Regression (ML + DL) | `ir-min` |
| Mammographic Mass | [`scripts/Mammographic_Mass/`](scripts/Mammographic_Mass/) | Classification (ML + DL) | `Severity` |
| Forest Fires | [`scripts/Forest_Fires/`](scripts/Forest_Fires/) | Regression (ML + DL) | `area` |
| Concrete Compressive Strength | [`scripts/Concrete_Compressive_Strength/`](scripts/Concrete_Compressive_Strength/) | Regression (ML + DL) | `Concrete compressive strength` |
| Parkinsons | [`scripts/Parkinsons/`](scripts/Parkinsons/) | Classification (ML + DL) | `status` |
| Blood Transfusion Service Center | [`scripts/Blood_Transfusion_Service_Center/`](scripts/Blood_Transfusion_Service_Center/) | Classification (ML + DL) | `Donated_Blood` |
| Acute Inflammations | [`scripts/Acute_Inflammations/`](scripts/Acute_Inflammations/) | Classification (ML + DL) | `nephritis` |
| Cardiotocography | [`scripts/Cardiotocography/`](scripts/Cardiotocography/) | Classification (ML + DL) | `CLASS` |
| Vertebral Column | [`scripts/Vertebral_Column/`](scripts/Vertebral_Column/) | Classification (ML + DL) | `class` |
| ILPD (Indian Liver Patient Dataset) | [`scripts/ILPD_Indian_Liver_Patient_Dataset/`](scripts/ILPD_Indian_Liver_Patient_Dataset/) | Classification (ML + DL) | `Selector` |
| Energy Efficiency | [`scripts/Energy_Efficiency/`](scripts/Energy_Efficiency/) | Regression (ML + DL) | `Y1` |
| Fertility | [`scripts/Fertility/`](scripts/Fertility/) | Classification (ML + DL) | `diagnosis` |
| ISTANBUL STOCK EXCHANGE | [`scripts/ISTANBUL_STOCK_EXCHANGE/`](scripts/ISTANBUL_STOCK_EXCHANGE/) | Time-Series Forecasting (ML + DL) | `ISE` |
| User Knowledge Modeling | [`scripts/User_Knowledge_Modeling/`](scripts/User_Knowledge_Modeling/) | Classification (ML + DL) | `UNS` |
| Banknote Authentication | [`scripts/Banknote_Authentication/`](scripts/Banknote_Authentication/) | Classification (ML + DL) | `class` |
| Thoracic Surgery Data | [`scripts/Thoracic_Surgery_Data/`](scripts/Thoracic_Surgery_Data/) | Classification (ML + DL) | `Risk1Yr` |
| Airfoil Self-Noise | [`scripts/Airfoil_Self_Noise/`](scripts/Airfoil_Self_Noise/) | Regression (ML + DL) | `scaled-sound-pressure` |
| Wholesale customers | [`scripts/Wholesale_customers/`](scripts/Wholesale_customers/) | Classification (ML + DL) | `Channel` |
| Tennis Major Tournament Match Statistics | [`scripts/Tennis_Major_Tournament_Match_Statistics/`](scripts/Tennis_Major_Tournament_Match_Statistics/) | Classification (ML + DL) | `Result` |
| Dow Jones Index | [`scripts/Dow_Jones_Index/`](scripts/Dow_Jones_Index/) | Time-Series Forecasting (ML + DL) | `percent_change_next_weeks_price` |
| Student Performance | [`scripts/Student_Performance/`](scripts/Student_Performance/) | Regression (ML + DL) | `G3` |
| Diabetic Retinopathy Debrecen | [`scripts/Diabetic_Retinopathy_Debrecen/`](scripts/Diabetic_Retinopathy_Debrecen/) | Classification (ML + DL) | `Class` |
| Chronic Kidney Disease | [`scripts/Chronic_Kidney_Disease/`](scripts/Chronic_Kidney_Disease/) | Classification (ML + DL) | `class` |
| Facebook Metrics | [`scripts/Facebook_Metrics/`](scripts/Facebook_Metrics/) | Regression (ML + DL) | `Total Interactions` |
| Drug Consumption (Quantified) | [`scripts/Drug_Consumption_Quantified/`](scripts/Drug_Consumption_Quantified/) | Classification (ML + DL) | `cannabis` |
| Website Phishing | [`scripts/Website_Phishing/`](scripts/Website_Phishing/) | Classification (ML + DL) | `Result` |
| YouTube Spam Collection | [`scripts/YouTube_Spam_Collection/`](scripts/YouTube_Spam_Collection/) | NLP Text Classification (ML + DL) | `CLASS` |
| Cervical Cancer (Risk Factors) | [`scripts/Cervical_Cancer_Risk_Factors/`](scripts/Cervical_Cancer_Risk_Factors/) | Classification (ML + DL) | `Biopsy` |
| Stock Portfolio Performance | [`scripts/Stock_Portfolio_Performance/`](scripts/Stock_Portfolio_Performance/) | Time-Series Forecasting (ML + DL) | `Annual Return` |
| Sales Transactions Weekly | [`scripts/Sales_Transactions_Weekly/`](scripts/Sales_Transactions_Weekly/) | Time-Series Forecasting (ML + DL) | `W51` |
| Daily Demand Forecasting Orders | [`scripts/Daily_Demand_Forecasting_Orders/`](scripts/Daily_Demand_Forecasting_Orders/) | Time-Series Forecasting (ML + DL) | `Total orders` |
| Autistic Spectrum Disorder Screening Data for Children | [`scripts/Autistic_Spectrum_Disorder_Screening_Data_for_Children/`](scripts/Autistic_Spectrum_Disorder_Screening_Data_for_Children/) | Classification (ML + DL) | `class` |
| Autism Screening Adult | [`scripts/Autism_Screening_Adult/`](scripts/Autism_Screening_Adult/) | Classification (ML + DL) | `class` |
| Absenteeism at work | [`scripts/Absenteeism_at_work/`](scripts/Absenteeism_at_work/) | Regression (ML + DL) | `Absenteeism time in hours` |
| Breast Cancer Coimbra | [`scripts/Breast_Cancer_Coimbra/`](scripts/Breast_Cancer_Coimbra/) | Classification (ML + DL) | `Classification` |
| Student Academics Performance | [`scripts/Student_Academics_Performance/`](scripts/Student_Academics_Performance/) | Classification (ML + DL) | `esp` |
| Real Estate Valuation | [`scripts/Real_Estate_Valuation/`](scripts/Real_Estate_Valuation/) | Regression (ML + DL) | `Y house price of unit area` |
| Travel Reviews | [`scripts/Travel_Reviews/`](scripts/Travel_Reviews/) | Clustering & PCA | Unsupervised |
| Facebook Live Sellers in Thailand | [`scripts/Facebook_Live_Sellers_in_Thailand/`](scripts/Facebook_Live_Sellers_in_Thailand/) | Clustering & PCA | Unsupervised |
| Hepatitis C Virus (HCV) for Egyptian patients | [`scripts/Hepatitis_C_Virus_HCV_for_Egyptian_patients/`](scripts/Hepatitis_C_Virus_HCV_for_Egyptian_patients/) | Classification (ML + DL) | `Baselinehistological staging` |
| Heart Failure Clinical Records | [`scripts/Heart_Failure_Clinical_Records/`](scripts/Heart_Failure_Clinical_Records/) | Classification (ML + DL) | `death_event` |
| Early Stage Diabetes Risk Prediction | [`scripts/Early_Stage_Diabetes_Risk_Prediction/`](scripts/Early_Stage_Diabetes_Risk_Prediction/) | Classification (ML + DL) | `class` |
| Cervical Cancer Behavior Risk | [`scripts/Cervical_Cancer_Behavior_Risk/`](scripts/Cervical_Cancer_Behavior_Risk/) | Classification (ML + DL) | `ca_cervix` |
| Estimation of Obesity Levels Based On Eating Habits and Physical Condition | [`scripts/Estimation_of_Obesity_Levels_Based_On_Eating_Habits_and_Physical_Condition/`](scripts/Estimation_of_Obesity_Levels_Based_On_Eating_Habits_and_Physical_Condition/) | Classification (ML + DL) | `NObeyesdad` |
| Rice (Cammeo and Osmancik) | [`scripts/Rice_Cammeo_and_Osmancik/`](scripts/Rice_Cammeo_and_Osmancik/) | Classification (ML + DL) | `Class` |
| Algerian Forest Fires | [`scripts/Algerian_Forest_Fires/`](scripts/Algerian_Forest_Fires/) | Classification (ML + DL) | `Classes` |
| Iranian Churn | [`scripts/Iranian_Churn/`](scripts/Iranian_Churn/) | Classification (ML + DL) | `Churn` |
| Bone marrow transplant: children | [`scripts/Bone_marrow_transplant_children/`](scripts/Bone_marrow_transplant_children/) | Classification (ML + DL) | `survival_status` |
| COVID-19 Surveillance | [`scripts/COVID_19_Surveillance/`](scripts/COVID_19_Surveillance/) | Classification (ML + DL) | `Categories` |
| HCV data | [`scripts/HCV_data/`](scripts/HCV_data/) | Classification (ML + DL) | `Category` |
| Student Performance on an Entrance Examination | [`scripts/Student_Performance_on_an_Entrance_Examination/`](scripts/Student_Performance_on_an_Entrance_Examination/) | Classification (ML + DL) | `Performance` |
| Productivity Prediction of Garment Employees | [`scripts/Productivity_Prediction_of_Garment_Employees/`](scripts/Productivity_Prediction_of_Garment_Employees/) | Time-Series Forecasting (ML + DL) | `actual_productivity` |
| Auction Verification | [`scripts/Auction_Verification/`](scripts/Auction_Verification/) | Classification (ML + DL) | `verification.result` |
| Glioma Grading Clinical and Mutation Features | [`scripts/Glioma_Grading_Clinical_and_Mutation_Features/`](scripts/Glioma_Grading_Clinical_and_Mutation_Features/) | Classification (ML + DL) | `Grade` |
| Land Mines | [`scripts/Land_Mines/`](scripts/Land_Mines/) | Classification (ML + DL) | `M` |
| Raisin | [`scripts/Raisin/`](scripts/Raisin/) | Classification (ML + DL) | `Class` |
| Higher Education Students Performance Evaluation | [`scripts/Higher_Education_Students_Performance_Evaluation/`](scripts/Higher_Education_Students_Performance_Evaluation/) | Classification (ML + DL) | `OUTPUT Grade` |
| Risk Factor Prediction of Chronic Kidney Disease | [`scripts/Risk_Factor_Prediction_of_Chronic_Kidney_Disease/`](scripts/Risk_Factor_Prediction_of_Chronic_Kidney_Disease/) | Classification (ML + DL) | `class` |
| Maternal Health Risk | [`scripts/Maternal_Health_Risk/`](scripts/Maternal_Health_Risk/) | Classification (ML + DL) | `RiskLevel` |
| Cirrhosis Patient Survival Prediction | [`scripts/Cirrhosis_Patient_Survival_Prediction/`](scripts/Cirrhosis_Patient_Survival_Prediction/) | Classification (ML + DL) | `Status` |
| National Health and Nutrition Health Survey 2013-2014 (NHANES) Age Prediction Subset | [`scripts/National_Health_and_Nutrition_Health_Survey_2013_2014_NHANES_Age_Prediction_Subset/`](scripts/National_Health_and_Nutrition_Health_Survey_2013_2014_NHANES_Age_Prediction_Subset/) | Classification (ML + DL) | `age_group` |
| AIDS Clinical Trials Group Study 175 | [`scripts/AIDS_Clinical_Trials_Group_Study_175/`](scripts/AIDS_Clinical_Trials_Group_Study_175/) | Classification (ML + DL) | `cid` |
| Forty Soybean Cultivars from Subsequent Harvests | [`scripts/Forty_Soybean_Cultivars_from_Subsequent_Harvests/`](scripts/Forty_Soybean_Cultivars_from_Subsequent_Harvests/) | Regression (ML + DL) | `GY` |
| Differentiated Thyroid Cancer Recurrence | [`scripts/Differentiated_Thyroid_Cancer_Recurrence/`](scripts/Differentiated_Thyroid_Cancer_Recurrence/) | Classification (ML + DL) | `Recurred` |
| Infrared Thermography Temperature | [`scripts/Infrared_Thermography_Temperature/`](scripts/Infrared_Thermography_Temperature/) | Regression (ML + DL) | `aveOralF` |
| National Poll on Healthy Aging (NPHA) | [`scripts/National_Poll_on_Healthy_Aging_NPHA/`](scripts/National_Poll_on_Healthy_Aging_NPHA/) | Classification (ML + DL) | `Number_of_Doctors_Visited` |
| Regensburg Pediatric Appendicitis | [`scripts/Regensburg_Pediatric_Appendicitis/`](scripts/Regensburg_Pediatric_Appendicitis/) | Classification (ML + DL) | `Diagnosis` |

## Installation

Each project has its own dependencies and installation instructions.

Navigate to the desired project directory:

```bash
cd Abalone #example
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

Run the project's main program:

```bash
python main.py
```

Each project provides an interactive command-line interface for selecting available analyses, configuring parameters, training models, and exporting results.

Refer to the individual project README for specific instructions and implementation details.

## Technologies

The projects primarily use:

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- UCI ML Repository (`ucimlrepo`)

Additional libraries are included only when required by a particular project.

## License

License refer to UCI Machine Learning
