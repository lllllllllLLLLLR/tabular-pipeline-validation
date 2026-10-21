from submission import train_model

local_train_dir = "./input_data/train" 

print("Testing train_model locally...")
trained_model = train_model(local_train_dir)
print("Success! Model trained and returned.")