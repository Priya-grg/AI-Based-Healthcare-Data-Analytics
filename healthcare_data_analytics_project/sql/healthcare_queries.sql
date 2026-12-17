-- Educational SQL examples for a synthetic dataset.
-- Import data/synthetic_healthcare_data.csv into a MySQL table named healthcare_records.
-- Suggested column types:
-- patient_id VARCHAR(20), age INT, gender VARCHAR(10), bmi DECIMAL(5,1),
-- glucose INT, systolic_bp INT, diastolic_bp INT, physical_activity VARCHAR(20),
-- smoking_status VARCHAR(5), family_history VARCHAR(5),
-- educational_demo_outcome TINYINT, age_group VARCHAR(10),
-- bmi_category VARCHAR(20), bp_category VARCHAR(40).

CREATE TABLE IF NOT EXISTS healthcare_records (
    patient_id VARCHAR(20) PRIMARY KEY,
    age INT,
    gender VARCHAR(10),
    bmi DECIMAL(5,1),
    glucose INT,
    systolic_bp INT,
    diastolic_bp INT,
    physical_activity VARCHAR(20),
    smoking_status VARCHAR(5),
    family_history VARCHAR(5),
    educational_demo_outcome TINYINT,
    age_group VARCHAR(10),
    bmi_category VARCHAR(20),
    bp_category VARCHAR(40)
);

-- 1. Total synthetic records
SELECT COUNT(*) AS total_records FROM healthcare_records;

-- 2. Records by age group
SELECT age_group, COUNT(*) AS record_count
FROM healthcare_records
GROUP BY age_group
ORDER BY record_count DESC;

-- 3. Average BMI by gender
SELECT gender, ROUND(AVG(bmi), 2) AS average_bmi
FROM healthcare_records
GROUP BY gender;

-- 4. Average glucose by BMI category
SELECT bmi_category, ROUND(AVG(glucose), 2) AS average_glucose
FROM healthcare_records
GROUP BY bmi_category;

-- 5. Distribution of the synthetic teaching label
SELECT educational_demo_outcome, COUNT(*) AS record_count
FROM healthcare_records
GROUP BY educational_demo_outcome;

-- 6. Physical activity breakdown
SELECT physical_activity, COUNT(*) AS record_count
FROM healthcare_records
GROUP BY physical_activity;

-- 7. Age group and demo outcome
SELECT age_group, educational_demo_outcome, COUNT(*) AS record_count
FROM healthcare_records
GROUP BY age_group, educational_demo_outcome
ORDER BY age_group, educational_demo_outcome;
