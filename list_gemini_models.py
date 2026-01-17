from google.generativeai import client
from google.generativeai import models

client.api_key = "YOUR_API_KEY"

# Convert generator to list
available_models = list(models.list_models())

# Print models
for model in available_models:
    print(model.name)

