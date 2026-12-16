import logging
import os

logger = logging.getLogger(__name__)


# Validate the order data before processing.
def validate_order_data(data):
    try:
        # Check that the data is not None.
        if data is None:
            return False
        # Check that the data has the required keys.
        if "id" not in data:
            return False
        return True
    except Exception as e:
        logger.error("Error validating order data: %s", e)
        raise


# Process the order data and return the result.
def process_order_data(data):
    # Validate the input data.
    if not validate_order_data(data):
        return None
    try:
        # Transform the order data.
        result = transform_order_data(data)
        logger.info("Processed order data successfully")
        return result
    except Exception as e:
        logger.error("Error processing order data: %s", e)
        raise


# Handle the order request and return the response.
def handle_order_request(request):
    # Validate the request.
    if request is None:
        return None
    try:
        # Extract the data from the request.
        data = request.get("data")
        result = process_order_data(data)
        logger.info("Handled order request successfully")
        return result
    except Exception as e:
        logger.error("Error handling order request: %s", e)
        raise


# Transform the order data.
def transform_order_data(data):
    try:
        # Copy the data to avoid mutating the input.
        result = dict(data)
        result["processed"] = True
        return result
    except Exception as e:
        logger.error("Error transforming order data: %s", e)
        raise


# Legacy formatter kept for compatibility.
def _format_order_response_legacy(response):
    return str(response)
