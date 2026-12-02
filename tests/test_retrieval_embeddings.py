"""Adapter contracts use a fake runtime; no model assets are fetched or inferred."""

from dataclasses import replace
from hashlib import sha256
import importlib.util
import inspect
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from league_knowledge_platform.retrieval_embeddings import LocalSentenceTransformerEmbedding
from league_knowledge_platform.retrieval_index_models import EmbeddingAsset, RetrievalIndexError, json_text
from retrieval_fixtures import profile


class MockPooler:
    def get_config_dict(self):return {"pooling_mode_mean_tokens":True}


class Transformer:
    modality_config={"text":{}}
    processing_kwargs={}
    query_expansion=None


class MockModel:
    max_seq_length=96
    def __init__(self):self.calls=[];self.first=Transformer()
    def get_embedding_dimension(self):return 16
    def __iter__(self):return iter((self.first,MockPooler()))
    def __getitem__(self,index):return (self.first,MockPooler())[index]
    def parameters(self):return iter((SimpleNamespace(dtype="torch.float32"),))
    def eval(self):return self
    def tokenizer(self,value,**kwargs):
        self.calls.append(("tokenizer",value,kwargs))
        return {"input_ids":list(range(len(value)+2))}
    def preprocess(self,values,**kwargs):
        self.calls.append(("preprocess",values,kwargs))
        ids=[self.tokenizer(v,**kwargs["processing_kwargs"]["text"])["input_ids"] for v in values]
        return {"input_ids":ids,"attention_mask":[[1]*len(v) for v in ids],"modality":"text"}
    def encode(self,values,**kwargs):
        self.calls.append(("encode",values,kwargs))
        return [(1.0,)+(0.0,)*15 for v in values]


class EmbeddingAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"bundle";self.path.mkdir()
        (self.path/"weights.safetensors").write_bytes(b"mock-runtime-only")
        self.spec=profile(assets=(EmbeddingAsset("weights.safetensors",sha256(b"mock-runtime-only").hexdigest()),),
            runtime_versions=tuple((k,"test") for k in ("sentence-transformers","transformers","torch","tokenizers")),
            pooling=sha256(json_text([("MockPooler",{"pooling_mode_mean_tokens":True})]).encode()).hexdigest())
        self.model=MockModel();self.factory=Mock(return_value=self.model)

    def runtime(self):
        return patch.dict(sys.modules,{"sentence_transformers":SimpleNamespace(SentenceTransformer=self.factory)})

    def test_loading_is_lazy_and_empty_batch_needs_no_runtime_or_assets(self):
        adapter=LocalSentenceTransformerEmbedding(self.path/"missing",self.spec)
        with patch("socket.create_connection",side_effect=AssertionError):
            self.assertEqual(adapter.embed_queries(()),())
            self.assertEqual(adapter.embed_passages(()),())
        self.assertIsNone(adapter._model)

    def test_local_only_factory_and_matching_profile_are_used_once(self):
        adapter=LocalSentenceTransformerEmbedding(self.path,self.spec)
        with self.runtime(),patch("league_knowledge_platform.retrieval_embeddings.version",return_value="test"):
            adapter.embed_queries(("one",));adapter.embed_passages(("two",))
        self.factory.assert_called_once()
        kwargs=self.factory.call_args.kwargs
        self.assertEqual(kwargs["device"],"cpu");self.assertIs(kwargs["local_files_only"],True)
        self.assertIs(kwargs["trust_remote_code"],False);self.assertIs(kwargs["model_kwargs"]["use_safetensors"],True)

    def test_query_passage_prefixes_are_distinct_and_not_double_applied(self):
        adapter=LocalSentenceTransformerEmbedding(self.path,self.spec)
        with self.runtime(),patch("league_knowledge_platform.retrieval_embeddings.version",return_value="test"):
            self.assertEqual(adapter.token_count("one",query=True),len("query: one")+2)
            a=adapter.embed_queries(("one",));adapter.embed_passages(("two",))
        calls=[c for c in self.model.calls if c[0]=="encode"]
        self.assertEqual([c[1] for c in calls],[["query: one"],["passage: two"]])
        self.assertTrue(all(c[2]["prompt"]=="" and c[2]["normalize_embeddings"] is False for c in calls))
        self.assertTrue(all(c[2]["processing_kwargs"]["text"]["truncation"] is False for c in calls))
        self.assertEqual(a,((1.,)+(0.,)*15,))
        self.assertTrue(all(c[2]["truncation"] is False for c in self.model.calls if c[0]=="tokenizer"))

    def test_long_query_or_passage_fails_before_encode(self):
        adapter=LocalSentenceTransformerEmbedding(self.path,self.spec)
        with self.runtime(),patch("league_knowledge_platform.retrieval_embeddings.version",return_value="test"):
            for method in (adapter.embed_queries,adapter.embed_passages):
                with self.assertRaises(RetrievalIndexError):method(("x"*1000,))
        self.assertFalse([c for c in self.model.calls if c[0]=="encode"])

    def test_missing_or_changed_assets_and_extra_inventory_never_load_model(self):
        for mode in ("missing","changed","extra"):
            with self.subTest(mode=mode):
                path=self.path
                if mode=="missing":path=self.path/"missing"
                elif mode=="changed":(self.path/"weights.safetensors").write_bytes(b"changed")
                else:
                    (self.path/"weights.safetensors").write_bytes(b"mock-runtime-only")
                    (self.path/"extra.json").write_bytes(b"{}")
                with self.runtime(),self.assertRaises(RetrievalIndexError):
                    LocalSentenceTransformerEmbedding(path,self.spec).embed_queries(("x",))
        self.factory.assert_not_called()

    def test_wrong_runtime_version_fails_before_model_load(self):
        with self.runtime(),patch("league_knowledge_platform.retrieval_embeddings.version",return_value="other"), \
             self.assertRaises(RetrievalIndexError) as caught:
            LocalSentenceTransformerEmbedding(self.path,self.spec).embed_queries(("x",))
        self.assertEqual(caught.exception.code,"RUNTIME_PROFILE");self.factory.assert_not_called()

    def test_pooling_dimension_capacity_and_dtype_mismatch_are_explicit(self):
        for attr,value in (("pooling","bad"),("dimensions",15),("max_tokens",100)):
            with self.subTest(attr=attr),self.runtime(),patch("league_knowledge_platform.retrieval_embeddings.version",return_value="test"), \
                 self.assertRaises(RetrievalIndexError):
                LocalSentenceTransformerEmbedding(self.path,replace(self.spec,**{attr:value})).embed_queries(("x",))

    def test_unsupported_processing_and_formatting_fail_before_encoding(self):
        for settings in ({"chat_template":{}},{"common":{"truncation":True}},{"text":{"unknown":True}}):
            self.model.first.processing_kwargs=settings
            with self.subTest(settings=settings),self.runtime(),patch("league_knowledge_platform.retrieval_embeddings.version",return_value="test"), \
                 self.assertRaises(RetrievalIndexError) as caught:
                LocalSentenceTransformerEmbedding(self.path,self.spec).embed_passages(("tail",))
            self.assertEqual(caught.exception.code,"PREPROCESSING_UNSUPPORTED")
        self.assertFalse([c for c in self.model.calls if c[0]=="encode"])

    def test_runtime_failure_does_not_disclose_text_or_retry(self):
        self.model.encode=Mock(side_effect=RuntimeError("private-query"))
        with self.runtime(),patch("league_knowledge_platform.retrieval_embeddings.version",return_value="test"), \
             self.assertRaises(RetrievalIndexError) as caught:
            LocalSentenceTransformerEmbedding(self.path,self.spec).embed_queries(("private-query",))
        self.assertEqual(caught.exception.code,"EMBEDDING_FAILED")
        self.assertNotIn("private-query",str(caught.exception));self.model.encode.assert_called_once()

    @unittest.skipUnless(importlib.util.find_spec("sentence_transformers"),"Optional local embedding runtime not installed")
    def test_installed_adapter_api_supports_local_only_contract_without_loading_model(self):
        from sentence_transformers import SentenceTransformer
        init=inspect.signature(SentenceTransformer)
        for name in ("model_name_or_path","device","local_files_only","trust_remote_code","model_kwargs"):
            self.assertIn(name,init.parameters)
        encode=inspect.signature(SentenceTransformer.encode)
        for name in ("prompt","normalize_embeddings","convert_to_numpy","show_progress_bar"):
            self.assertIn(name,encode.parameters)
        self.assertTrue(hasattr(SentenceTransformer,"get_embedding_dimension"))
        self.assertTrue(hasattr(SentenceTransformer,"preprocess"))

    @unittest.skipUnless(importlib.util.find_spec("sentence_transformers"),"Optional local embedding runtime not installed")
    def test_installed_runtime_roundtrip_with_locally_generated_random_tiny_test_model(self):
        # Random test weights are generated locally, not downloaded/pretrained.
        # This proves serialization/loading/encoding contracts only, not quality.
        from importlib.metadata import version
        import torch
        from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from sentence_transformers import SentenceTransformer, models
        base=self.path.parent/"tiny-base";base.mkdir()
        vocab={word:i for i,word in enumerate(("[UNK]","[CLS]","[SEP]","[PAD]","[MASK]","wave","query","passage",":","tail"))}
        tokenizer=Tokenizer(WordLevel(vocab,unk_token="[UNK]"));tokenizer.pre_tokenizer=Whitespace()
        tokenizer.post_processor=TemplateProcessing(single="[CLS] $A [SEP]",special_tokens=[("[CLS]",1),("[SEP]",2)])
        fast=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token="[UNK]",cls_token="[CLS]",
            sep_token="[SEP]",pad_token="[PAD]",mask_token="[MASK]",model_max_length=32)
        fast.save_pretrained(base)
        with torch.random.fork_rng():
            model=BertModel(BertConfig(vocab_size=len(vocab),hidden_size=8,num_hidden_layers=1,
                                     num_attention_heads=2,intermediate_size=16,max_position_embeddings=32))
            model.save_pretrained(base,safe_serialization=True)
        with patch("socket.create_connection",side_effect=AssertionError("No network")):
            transformer=models.Transformer(str(base),max_seq_length=32,
                model_args={"local_files_only":True},tokenizer_args={"local_files_only":True})
            tiny=SentenceTransformer(modules=[transformer,models.Pooling(8,pooling_mode="mean")],device="cpu")
            bundle=self.path.parent/"tiny-bundle";tiny.save(str(bundle),create_model_card=False,safe_serialization=True)
            assets=tuple(EmbeddingAsset(p.relative_to(bundle).as_posix(),sha256(p.read_bytes()).hexdigest())
                         for p in bundle.rglob("*") if p.is_file())
            pooling=[(m.__class__.__name__,m.get_config_dict() if hasattr(m,"get_config_dict") else None)
                     for m in tiny if m.__class__.__name__!="Transformer"]
            spec=profile(model_id="random-tiny-contract-test-not-quality",revision="local-test-v1",dimensions=8,max_tokens=32,
                assets=assets,pooling=sha256(json_text(pooling).encode()).hexdigest(),runtime_versions=tuple(
                    (name,version(name)) for name in ("sentence-transformers","transformers","torch","tokenizers")))
            adapter=LocalSentenceTransformerEmbedding(bundle,spec)
            q=adapter.embed_queries(("wave",));p=adapter.embed_passages(("wave",))
            self.assertEqual((len(q),len(p),len(q[0])),(1,1,8))
            self.assertAlmostEqual(math.hypot(*q[0]),1.)
            self.assertEqual(adapter.runtime_settings["device"],"cpu")
            with self.assertRaises(RetrievalIndexError) as caught:adapter.embed_queries(("wave "*40,))
            self.assertEqual(caught.exception.code,"QUERY_CAPACITY")

            # Reproduce serialized limits that previously truncated vectors while
            # raw-tokenizer checks accepted the text. Also add native formatting
            # tokens: effective counts must include them on both encoding sides.
            tiny[0].processing_kwargs={"text":{"max_length":4,"truncation":True},
                                       "common":{"return_tensors":"np"}}
            tiny[0].tokenizer.backend_tokenizer.post_processor=TemplateProcessing(
                single="[CLS] [MASK] $A [SEP]",special_tokens=[("[CLS]",1),("[MASK]",4),("[SEP]",2)])
            override_bundle=self.path.parent/"override-bundle"
            tiny.save(str(override_bundle),create_model_card=False,safe_serialization=True)
            override_assets=tuple(EmbeddingAsset(p.relative_to(override_bundle).as_posix(),sha256(p.read_bytes()).hexdigest())
                                  for p in override_bundle.rglob("*") if p.is_file())
            controlled=LocalSentenceTransformerEmbedding(override_bundle,replace(spec,assets=override_assets))
            controlled.prepare()
            first=controlled._model[0]
            self.assertEqual(first.processing_kwargs["text"]["max_length"],4)
            original=first.preprocess;observed=[]
            def observe(inputs,**kwargs):
                features=original(inputs,**kwargs)
                ids=features["input_ids"].tolist();masks=features["attention_mask"].tolist()
                observed.extend(tuple(v for v,m in zip(row,mask) if m) for row,mask in zip(ids,masks))
                return features
            value="wave wave wave wave tail"
            for is_query,method,prefix in ((True,controlled.embed_queries,spec.query_prefix),
                                          (False,controlled.embed_passages,spec.passage_prefix)):
                observed.clear()
                expected=tuple(controlled._model.tokenizer(prefix+value,add_special_tokens=True,truncation=False)["input_ids"])
                with patch.object(first,"preprocess",side_effect=observe):
                    self.assertEqual(controlled.token_count(value,query=is_query),len(expected))
                    vectors=method((value,))
                self.assertEqual(len(vectors),1)
                self.assertGreaterEqual(len(observed),3)  # Explicit count, embed preflight, actual encode.
                self.assertTrue(all(row==expected for row in observed))
                self.assertIn(vocab["tail"],observed[-1])
                with patch.object(controlled._model,"encode",side_effect=AssertionError("No over-capacity inference")):
                    with self.assertRaises(RetrievalIndexError):method(("wave "*29+"tail",))

            from league_knowledge_platform.retrieval_index_projection import passage_windows
            long_text="wave "*60+"tail"
            windows=passage_windows(long_text,controlled)
            self.assertEqual("".join(w[2] for w in windows),long_text)
            self.assertEqual(len(controlled.embed_passages(tuple(w[2] for w in windows))),len(windows))


if __name__=="__main__":unittest.main()
