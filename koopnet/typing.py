from typing import NamedTuple
from types import SimpleNamespace
from jaxtyping import Float, Complex, Array
import json
from json import JSONEncoder
from copy import deepcopy

class LinalgDecomposition(NamedTuple):
    values: Complex[Array, "values"]
    vectors: Complex[Array, "n vectors"]

class RealLinalgDecomposition(NamedTuple):
    values: Float[Array, "values"]
    vectors: Float[Array, "n vectors"]

def parse_nested_namespaces(obj:dict) -> dict:
    _d = deepcopy(obj)
    for k, v in _d.items():
        if isinstance(v, SimpleNamespace):
            _d[k] = parse_nested_namespaces(v.__dict__)
    return _d

class JsonObj(SimpleNamespace):
    def to_json_str(self) -> str:
        return json.dumps(self, cls=NameSpaceEncoder)
    def keys(self):
            return self.__dict__.keys()
    def __getitem__(self, key):
        return self.__dict__[key]
    def get(self, key, default=None):
        return self.__dict__.get(key, default)
    def __contains__(self, key):
        return key in self.__dict__
    def to_dict(self):
        return parse_nested_namespaces(self.__dict__)

#From https://gist.github.com/jdthorpe/313cafc6bdaedfbc7d8c32fcef799fbf
class NameSpaceEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, JsonObj):
            return obj.__dict__
        return json.JSONEncoder.default(self, obj)