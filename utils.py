def process_data(data):
    result = []
    for item in data:
        if item > 0:
            result.append(item * 2)
        else:
            result.append(0)
    return result

def helper_function():
    return True

GLOBAL_CONFIG = {
    'setting1': True,
    'setting2': False,
    'debug_mode': True
}
