from datetime import datetime
from zoneinfo import ZoneInfo


def init_log(filepath, print_msg=True):
    """  
    Initialise log file
    """

    # Get script start time
    start_time = datetime.now(ZoneInfo("Australia/Sydney"))

    # Add script start time to  log
    with open(filepath, "a", encoding="utf-8") as f:
        f.write("\n################################################") 
        f.write(f'\nScript start time: {start_time}\n')

    # Print msg
    if print_msg:
        print(f'\nScript start time: {start_time}\n')


def log_msg(msg, filepath, print_msg=True):
    """  
    Append message to log file
    """

    # Get timestamp of message
    timestamp = datetime.now(ZoneInfo("Australia/Sydney"))

    # Add timestamp to  msg to log
    log_msg = f"{timestamp} - {msg}\n"

    # Append msg to log file
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(log_msg)
    
    # Print msg
    if print_msg:
        print(log_msg)