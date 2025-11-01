from __future__ import annotations

 

def try_import(name):
    try:
        if "." in name:
            return __import__(name, fromlist=["*"])
        return __import__(name)
    except:
        return None

def require(module_name, extra):
    try:
        return __import__(module_name, fromlist=["*"])
    except Exception as e:
        raise RuntimeError(
            f"Missing optional dependency '{module_name}'.\n"
            f"Install with: pip install \"vizflow[{extra}]\""
        )

def find_inplace_ops(model):
    names = []
    try:
        for name, m in model.named_modules():
            if name == "":
                continue
            if hasattr(m, "inplace") and getattr(m, "inplace"):
                names.append(name)
    except:
        pass
    return names

def make_non_inplace(model):
    count = 0
    try:
        for name, child in model.named_children():
            if hasattr(child, "inplace") and getattr(child, "inplace"):
                try:
                    child.inplace = False
                    count += 1
                except:
                    pass
            count += make_non_inplace(child)
    except:
        pass
    return count
