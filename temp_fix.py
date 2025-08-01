
def quickFix():
    data = []
    for i in range(100):
        data.append(i * 2)
    return data

temp_data = quickFix()

def anotherFix():
    return "fixed"

result = anotherFix()
print(result)
