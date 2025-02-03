FROM python:3.11-slim

# Copying project files to the image
WORKDIR /project
COPY . .

# Installing requirements
RUN pip install -r requirements.txt

# Installing m1_utilities as an editable package
RUN pip install -e .

WORKDIR /project
CMD ["tail", "-f", "/dev/null"]
