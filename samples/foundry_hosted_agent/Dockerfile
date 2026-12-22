FROM python:3.12-slim
WORKDIR /app
# Build the wheel first: python -m pip wheel --no-deps -w samples/foundry_hosted_agent .
COPY requirements.txt fabric_search-*.whl ./
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .
RUN useradd --create-home agent
USER agent
EXPOSE 8088
CMD ["python", "main.py"]
