FROM python:3.11-slim

# Copying project files to the image
WORKDIR /fl
COPY fl_core/ setup.py requirements.txt ./

# Installing requirements
RUN pip install -r requirements.txt

# Installing fl_core as an editable package
RUN pip install -e .

# Start the container
WORKDIR /fl
CMD ["tail", "-f", "/dev/null"]
