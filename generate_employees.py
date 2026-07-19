import pandas as pd
from faker import Faker

fake = Faker("en_IN")
Faker.seed(42)

# Load original dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

names = []
emails = []

for _ in range(len(df)):
    name = fake.name()

    names.append(name)

    emails.append(
        name.lower()
        .replace(" ", ".")
        .replace("'", "")
        + "@retainai.com"
    )

# Create new columns
df["EmployeeID"] = [
    f"EMP{1000+i}" for i in range(len(df))
]

df["EmployeeName"] = names

df["Email"] = emails

# Save new dataset
df.to_csv("employees_master.csv", index=False)

print("✅ employees_master.csv created successfully!")