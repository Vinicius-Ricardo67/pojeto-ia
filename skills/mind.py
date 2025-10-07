def hello():
    return "Oi!"

import importlib
import skills.hello as hello_module

new_code = "def hello():\n           return 'Olá, agora codificado!'"

with open("skills/mind.py", "w") as f:
    f.write(new_code)

importlib.reload(hello_module)
print(hello_module.hello())