So in each of the context within the pubmedqa dataset there are the following fields: ['contexts', 'labels'].

Labels is where the fields of the paper lies i.e. ['BACKGROUND', 'RESULTS']

Contexts is where the real text lives for the labeled sections. 

The idea is to chunk the document by label so that the LLM can reference the right section depending on the question. The label should be metadata as well as the pubid. 

The parent dict contains the whole of pubmedqa[context][contexts] as one string. This makes it easier to reference the whole document at once so that out answers can be proven true by the verifier node. 