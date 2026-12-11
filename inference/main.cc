#include<cmath>
#include<vector>

using tensor=std::vector<float>;


struct TransformerInput{
    //this is for attention
    tensor qWeigths,KWeights,VWeights;
    tensor qBiases,KBiases,VBiases;

    //this is for mlp
     tensor l1Weights,l2Weights;
     tensor l1Biases,l2Biases;

     tensor oWeights,oBiases;

     //this is for layernorm
     tensor lnAtteWeights,lnAttBiases;
     tensor lnMlpWeights,lnMlpBiases;
};
struct gptWeights {
  tensor embeddingWeights, positionalEmbeddingWeights;
  std::vector<TransformerInput> transformerWeights;
  tensor finalWeights, finalBiases;

  gptWeights() : transformerWeights(NUM_LAYERS) {
    auto readFromFileStream = [](std::vector<float> &vec, std::ifstream &stream,
                                 int maxCount = 0) {
      float input;
      if (maxCount > 0) {
        while (maxCount-- > 0 && stream >> input)
          vec.push_back(input);
      } else {
        while (stream >> input)
          vec.push_back(input);
      }
    };

    auto load = [&](tensor &dest, const std::string &path) {
      std::ifstream f(path);
      if (!f) {
        std::cerr << "failed to open " << path << "\n";
        std::exit(1);
      }
      readFromFileStream(dest, f);
    };

    // HF Conv1D c_attn weight is (768, 2304) = (in, out), fused as [Q|K|V]
    auto loadFusedQkv = [&](TransformerInput &layer,
                            const std::string &prefix) {
      const int nEmb = EMBEDDING_DIMENSION;
      const int nFused = 3 * nEmb;

      {
        std::ifstream f(prefix + ".attn.c_attn.bias.txt");
        readFromFileStream(layer.qBiases, f, nEmb);
        readFromFileStream(layer.kBiases, f, nEmb);
        readFromFileStream(layer.vBiases, f, nEmb);
      }

      {
        std::ifstream f(prefix + ".attn.c_attn.weight.txt");
        float x;
        layer.qWeights.reserve(nEmb * nEmb);
        layer.kWeights.reserve(nEmb * nEmb);
        layer.vWeights.reserve(nEmb * nEmb);
        for (int row = 0; row < nEmb; row++) {
          for (int col = 0; col < nFused; col++) {
            f >> x;
            if (col < nEmb)
              layer.qWeights.push_back(x);
            else if (col < 2 * nEmb)
              layer.kWeights.push_back(x);
            else
              layer.vWeights.push_back(x);
          }
        }
      }
    };

    std::cerr << "loading embedding weights...\n";
    load(embeddingWeights, "../weights/transformer.wte.weight.txt");
    load(positionalEmbeddingWeights, "../weights/transformer.wpe.weight.txt");

    for (int i = 0; i < NUM_LAYERS; i++) {
      auto &layer = transformerWeights[i];
      std::string prefix = "../weights/transformer.h." + std::to_string(i);
      std::cerr << "loading layer " << i << "...\n";

      load(layer.lnAttnWeights, prefix + ".ln_1.weight.txt");
      load(layer.lnAttnBiases, prefix + ".ln_1.bias.txt");

      loadFusedQkv(layer, prefix);

      load(layer.oWeights, prefix + ".attn.c_proj.weight.txt");
      load(layer.oBiases, prefix + ".attn.c_proj.bias.txt");

      load(layer.lnMlpWeights, prefix + ".ln_2.weight.txt");
      load(layer.lnMlpBiases, prefix + ".ln_2.bias.txt");

      load(layer.l1Weights, prefix + ".mlp.c_fc.weight.txt");
      load(layer.l1Biases, prefix + ".mlp.c_fc.bias.txt");
      load(layer.l2Weights, prefix + ".mlp.c_proj.weight.txt");
      load(layer.l2Biases, prefix + ".mlp.c_proj.bias.txt");
    }

    load(finalWeights, "../weights/transformer.ln_f.weight.txt");
    load(finalBiases, "../weights/transformer.ln_f.bias.txt");
    std::cerr << "weights loaded.\n";
  }
};

void loadVocab(){

}
void loadWeights(){

    auto readFromFileStream=[]{
    (std::vector<float> vec,std::ifstream &stream,
        int maxCount=0){
            float input;
            if(maxCount>0){
                
            while(stream>>input){
                vec.push_back(input);

                maxCount--;
                if(maxCount==0)
                    break;
                
            }
        }
        while(stream>>input){
            vec.push_back(input);
        }

    }
};



}

void multiHeadAttention(){

}
void addVectors(){

}
float gelu(float x){
    return 0.5 * x * 
    (1 + std::tanh(std::sqrt(2 / M_PI) *
     (x + 0.044715 * std::pow(x, 3))));

}
void softmax(){

}
void gettokenEmbedding(){

}
void tokenize(){

}
void getTokenFromTokenId(){

}
int gpt(){

}



int main(){

    // load weights




}