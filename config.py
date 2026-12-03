"""config.py - shared constants (column names, allowed values). Used by every module."""

# One flat table: one row per farmer. farmer_id is an ANONYMOUS code (no names anywhere).
COLUMNS = ["farmer_id", "barangay", "age_group", "sex", "farm_size_ha", "crop_type", "land_tenure",
           "years_farming", "assistance_type", "assistance_year", "assistance_count"]
DATA_COLUMNS = COLUMNS[1:]                      # everything except farmer_id

# The 10 barangays of Bunawan, Agusan del Sur
BARANGAYS = ["Alegria", "Bunawan Brook", "Consuelo", "Imelda", "Libertad", "Mambalili",
             "Nueva Era", "Poblacion", "San Marcos", "San Teodoro"]
AGE_ORDER = ["18-29", "30-39", "40-49", "50-59", "60+"]
SEXES = ["Male", "Female"]
CROPS = ["Rice", "Corn", "Banana", "Coconut", "Vegetables"]
TENURES = ["Owner", "Tenant", "Lessee"]
ASSIST_TYPES = ["Seeds", "Fertilizer", "Equipment", "Training", "None"]

NUM_COLS = ["farm_size_ha", "years_farming", "assistance_year", "assistance_count"]
TEXT_COLS = ["barangay", "age_group", "sex", "crop_type", "land_tenure", "assistance_type"]
LEVELS = ["Low", "Medium", "High"]

# "None" is a real value of assistance_type, so it must NOT be read as a missing value
NA_VALUES = ["", "NA", "N/A", "NaN", "nan", "NULL", "null"]
