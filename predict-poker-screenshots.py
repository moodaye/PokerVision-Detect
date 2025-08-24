from ultralytics import YOLO
import json

# Load your trained model (this is all you need)
model = YOLO('./models/best.pt')

# Make predictions
results = model('test_image1.jpg')  # replace with your image path

# Get JSON output
json_output = results[0].tojson()
print(json_output)

# Save JSON to file
with open('output.json', 'w') as f:
	f.write(json_output)

#results[0].save('output.jpg')