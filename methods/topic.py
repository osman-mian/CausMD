from methods.topicUtils.topic import Topic
from methods.base import baseMethod
import networkx as nx
class TOPICX(baseMethod):
    def __init__(self,**kw_args):
        super().__init__("Topic_"+str(kw_args.get('regularize',False)),**kw_args)
        
    def run(self,data,data_type=None,headers=None, pre_select=None):
        graph = None
        try:
            top = Topic(**self.kwargs)
            g, _ = top.fit(data)
            graph = nx.to_numpy_array(g)
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
