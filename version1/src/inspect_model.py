import torch
import os

from config import MODEL_PATH

model_path = os.path.join(
    MODEL_PATH,
    "best_model.pth"
)

#Check whether the model exists
print("Model exists: ", os.path.exists(model_path))

#Load saved parameters
state_dict = torch.load(
    model_path,
    map_location = "cpu",
    weights_only= True
)

#Display parameter names and shape
for name, parameter in state_dict.items():
    print(name, parameter.shape)

#Calculate total parameters
total_parameters = sum(
    parameter.numel()
    for parameter in state_dict.values()
)

print("Total parameters: ",total_parameters)