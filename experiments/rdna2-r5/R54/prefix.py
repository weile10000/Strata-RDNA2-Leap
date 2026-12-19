"""Explicit Strata HTTP hints for a known immutable text prefix."""
def shared_text(messages,index,stable):
    if not isinstance(index,int) or isinstance(index,bool) or not 0<=index<len(messages):
        raise ValueError('invalid message index')
    value=messages[index].get('content')
    if not isinstance(value,str) or not isinstance(stable,str) or not stable or not value.startswith(stable):
        raise ValueError('missing or inconsistent stable text')
    return {'strata_prefix':{'message':index,'chars':len(stable)}}
