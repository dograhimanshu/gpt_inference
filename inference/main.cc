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


     TransormerInput(){
        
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