在 Python 3.13 中，“内置模块”通常指 `builtins` 模块（即无需任何 `import` 就可以在代码任何地方直接调用的全局名称）。

需要注意的是，`builtins` 中除了**内置函数**，还包含**内置类型/类**（如 `int`、`str`、`list`、`dict` 等，它们在调用时表现得像构造函数）以及**内置常量**和**内置异常**（如你上一问提到的 `SystemExit`）。

Python 3.13 的内置可调用对象（函数与类型构造器）总计 **71 个**（与 Python 3.12 保持一致，3.13 没有新增或删除全局内置函数，主要是在部分函数的参数或内部实现上做了优化，例如移除了一些已弃用的参数/特性）。

以下按功能分类整理出这 71 个内置函数与类型：

---

### 1. 类型与数据结构转换（23 个）

这些本质上是内置类（Class），调用它们会创建对应类型的实例或进行类型转换：

- **基础标量：** `int()`, `float()`, `complex()`, `bool()`, `str()`
- **二进制与字节序列：** `bytes()`, `bytearray()`, `memoryview()`
- **容器集合：** `list()`, `tuple()`, `dict()`, `set()`, `frozenset()`
- **范围与切片：** `range()`, `slice()`
- **面向对象描述符/基类：** `object()`, `type()`, `property()`, `classmethod()`, `staticmethod()`, `super()`
- **字符串与编码表示：** `ascii()`, `repr()`

---

### 2. 数学与数值运算（8 个）

- `abs(x)`：返回绝对值（复数则返回模）。
- `divmod(a, b)`：同时返回商和余数的元组 `(a // b, a % b)`。
- `max(iterable, ...)` / `min(iterable, ...)`：返回最大值 / 最小值。
- `pow(base, exp, mod=None)`：幂运算，带 `mod` 时高效计算模幂 `(base ** exp) % mod`。
- `round(number, ndigits=None)`：四舍五入（采用银行家舍入法，即奇进偶舍）。
- `sum(iterable, start=0)`：对可迭代对象求和。

---

### 3. 进制转换与字符编码（5 个）

- `bin(x)`：整数转二进制字符串（如 `'0b101'`）。
- `oct(x)`：整数转八进制字符串（如 `'0o10'`）。
- `hex(x)`：整数转十六进制字符串（如 `'0xff'`）。
- `chr(i)`：Unicode 码点整数转对应字符（如 `chr(97) -> 'a'`）。
- `ord(c)`：单个字符转对应的 Unicode 码点整数（如 `ord('a') -> 97`）。

---

### 4. 迭代与序列操作（11 个）

- `len(s)`：返回对象的长度或元素个数。
- `iter(object, ...)`：获取迭代器。
- `next(iterator, default)`：获取迭代器的下一个元素。
- `aiter(async_iterable)`：获取异步迭代器（Python 3.10+）。
- `anext(async_iterator, default)`：获取异步迭代器的下一个元素（Python 3.10+）。
- `enumerate(iterable, start=0)`：生成带索引的 `(index, value)` 枚举对象。
- `zip(*iterables, strict=False)`：并行聚合多个可迭代对象。
- `map(function, iterable, ...)`：将函数映射到可迭代对象的每个元素上。
- `filter(function, iterable)`：过滤出使函数返回真值的元素。
- `reversed(seq)`：返回反向迭代器。
- `sorted(iterable, *, key=None, reverse=False)`：返回排序后的新列表。

---

### 5. 逻辑判断（3 个）

- `all(iterable)`：当可迭代对象中所有元素为真（或为空）时返回 `True`。
- `any(iterable)`：当可迭代对象中任一元素为真时返回 `True`。
- `callable(object)`：检查对象是否可被调用（如函数、类、实现了 `__call__` 的实例）。

---

### 6. 对象属性与反射检查（9 个）

- `getattr(object, name, default)`：获取对象属性。
- `setattr(object, name, value)`：设置对象属性。
- `delattr(object, name)`：删除对象属性。
- `hasattr(object, name)`：判断对象是否包含指定属性。
- `isinstance(object, classinfo)`：判断对象是否是指定类（或其子类）的实例。
- `issubclass(class, classinfo)`：判断类是否是指定类的子类。
- `dir([object])`：返回对象的有效属性列表（无参时返回当前局部作用域名称列表）。
- `id(object)`：返回对象的唯一标识（在 CPython 中即内存地址）。
- `hash(object)`：返回可哈希对象的哈希值。

---

### 7. 输入输出与格式化（4 个）

- `print(*objects, sep=' ', end='\n', file=None, flush=False)`：打印输出到流（默认标准输出）。
- `input([prompt])`：从标准输入读取一行字符串。
- `open(file, mode='r', ...)`：打开文件并返回对应的文件流对象。
- `format(value, format_spec='')`：按照格式化规范格式化单个值。

---

### 8. 作用域、动态执行与调试（8 个）

- `globals()`：返回当前全局符号表的字典。
- `locals()`：返回当前局部符号表的字典（**注意：在 Python 3.13 中，PEP 667 落地，在函数内部修改 `locals()` 返回的字典有了明确且一致的语义规范**）。
- `vars([object])`：返回对象的 `__dict__` 属性；无参时等价于 `locals()`。
- `compile(source, filename, mode, ...)`：将源代码编译为代码对象（Code Object）或 AST 对象。
- `eval(expression, globals=None, locals=None)`：动态求值单个 Python 表达式。
- `exec(object, globals=None, locals=None, *, closure=None)`：动态执行 Python 代码块。
- `breakpoint(*args, **kws)`：触发调试器断点（默认进入 `pdb`）。
- `help([object])`：启动内置的交互式帮助系统。

---

### 9. 内置常量

这些名称无需导入即可使用；其中 `True`、`False`、`None` 也是 Python 关键字。

- `False`、`True`：布尔假值与真值。
- `None`：表示空值或缺少值的单例对象。
- `NotImplemented`：二元特殊方法（如 `__eq__`、`__add__`）无法处理给定操作数时可返回的特殊值；它不同于异常 `NotImplementedError`，不要用布尔判断测试它。
- `Ellipsis`（也可写作 `...`）：省略号对象，常见于多维数组索引等场景。
- `__debug__`：正常运行时为 `True`，使用 `-O` 优化选项时为 `False`；不能赋值修改。

---

### 10. 内置异常

所有内置异常都可直接引用。常见的捕获入口是 `Exception`；`SystemExit`、`KeyboardInterrupt` 和 `GeneratorExit` 直接继承 `BaseException`，通常不应被普通的 `except Exception` 捕获。

Python 3.13 的主要内置异常层级如下（缩进表示继承关系）：

```text
BaseException
├── BaseExceptionGroup
│   └── ExceptionGroup（同时继承 Exception）
├── GeneratorExit
├── KeyboardInterrupt
├── SystemExit
└── Exception
    ├── ArithmeticError
    │   ├── FloatingPointError
    │   ├── OverflowError
    │   └── ZeroDivisionError
    ├── AssertionError
    ├── AttributeError
    ├── BufferError
    ├── EOFError
    ├── ImportError
    │   └── ModuleNotFoundError
    ├── LookupError
    │   ├── IndexError
    │   └── KeyError
    ├── MemoryError
    ├── NameError
    │   └── UnboundLocalError
    ├── OSError
    │   ├── BlockingIOError
    │   ├── ChildProcessError
    │   ├── ConnectionError
    │   │   ├── BrokenPipeError
    │   │   ├── ConnectionAbortedError
    │   │   ├── ConnectionRefusedError
    │   │   └── ConnectionResetError
    │   ├── FileExistsError
    │   ├── FileNotFoundError
    │   ├── InterruptedError
    │   ├── IsADirectoryError
    │   ├── NotADirectoryError
    │   ├── PermissionError
    │   ├── ProcessLookupError
    │   └── TimeoutError
    ├── ReferenceError
    ├── RuntimeError
    │   ├── NotImplementedError
    │   ├── PythonFinalizationError（Python 3.13 新增）
    │   └── RecursionError
    ├── StopAsyncIteration
    ├── StopIteration
    ├── SyntaxError
    │   └── IndentationError
    │       └── TabError
    ├── SystemError
    ├── TypeError
    ├── ValueError
    │   └── UnicodeError
    │       ├── UnicodeDecodeError
    │       ├── UnicodeEncodeError
    │       └── UnicodeTranslateError
    └── Warning
        ├── BytesWarning
        ├── DeprecationWarning
        ├── EncodingWarning
        ├── FutureWarning
        ├── ImportWarning
        ├── PendingDeprecationWarning
        ├── ResourceWarning
        ├── RuntimeWarning
        ├── SyntaxWarning
        ├── UnicodeWarning
        └── UserWarning
```

常见说明：

- `SystemExit`：调用 `sys.exit()` 时引发；脚本顶层未捕获时由解释器退出。
- `StopIteration` / `StopAsyncIteration`：分别用于结束同步 / 异步迭代，通常由迭代协议处理。
- `OSError`：操作系统或文件 I/O 错误的基类；`IOError` 和 `EnvironmentError` 是它的别名。
- `ExceptionGroup`：将多个异常组合起来；可用 `except*` 按类型分别处理异常组中的成员。
- `Warning` 及其子类：警告类别，默认多数只显示警告，不会像普通异常一样中断执行。

---

### 补充：特殊内置名称（不严格算普通函数，但可直接调用）

- `__import__(name, ...)`：`import` 语句底层调用的函数（日常开发建议用 `importlib.import_module()` 替代）。
- `exit` 和 `quit`：通常由 `site` 模块在交互式命令行中提供的退出辅助对象，不是 `builtins` 模块定义的内置常量；脚本中建议使用 `raise SystemExit` 或 `sys.exit()`。
