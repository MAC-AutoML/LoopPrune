// Own all descriptors; GPU workspaces remain supplied by the Python model.
#include <cusparseLt.h>
#include <cstdint>
#include <memory>

struct SearchPlan {
  cusparseLtHandle_t handle{};
  cusparseLtMatDescriptor_t sparse{},dense{},result{};
  cusparseLtMatmulDescriptor_t mm{};
  cusparseLtMatmulAlgSelection_t alg{};
  cusparseLtMatmulPlan_t plan{};
  bool h=false,a=false,b=false,c=false,p=false;
  size_t workspace=0;
  ~SearchPlan(){
    if(p)cusparseLtMatmulPlanDestroy(&plan);
    if(c)cusparseLtMatDescriptorDestroy(&result);
    if(b)cusparseLtMatDescriptorDestroy(&dense);
    if(a)cusparseLtMatDescriptorDestroy(&sparse);
    if(h)cusparseLtDestroy(&handle);
  }
};
static thread_local int last_error=0;
#define CHECK(expr) do { auto rc=(expr);if(rc!=CUSPARSE_STATUS_SUCCESS){last_error=int(rc);return nullptr;} } while(0)
extern "C" int search_plan_last_error(){return last_error;}
extern "C" void* create_search_plan(int n,int m,int k,int dense_row,int output_col,
    int algorithm,int split_k,int split_mode,int buffers,int attributes,int iterations){
  auto q=std::make_unique<SearchPlan>();auto p=q.get();last_error=0;
  CHECK(cusparseLtInit(&p->handle));p->h=true;
  CHECK(cusparseLtStructuredDescriptorInit(&p->handle,&p->sparse,n,k,k,16,CUDA_R_16BF,
      CUSPARSE_ORDER_ROW,CUSPARSELT_SPARSITY_50_PERCENT));p->a=true;
  CHECK(cusparseLtDenseDescriptorInit(&p->handle,&p->dense,dense_row?k:m,dense_row?m:k,
      dense_row?m:k,16,CUDA_R_16BF,CUSPARSE_ORDER_ROW));p->b=true;
  CHECK(cusparseLtDenseDescriptorInit(&p->handle,&p->result,n,m,output_col?n:m,16,
      CUDA_R_16BF,output_col?CUSPARSE_ORDER_COL:CUSPARSE_ORDER_ROW));p->c=true;
  CHECK(cusparseLtMatmulDescriptorInit(&p->handle,&p->mm,CUSPARSE_OPERATION_NON_TRANSPOSE,
      dense_row?CUSPARSE_OPERATION_NON_TRANSPOSE:CUSPARSE_OPERATION_TRANSPOSE,
      &p->sparse,&p->dense,&p->result,&p->result,CUSPARSE_COMPUTE_32F));
  CHECK(cusparseLtMatmulAlgSelectionInit(&p->handle,&p->alg,&p->mm,CUSPARSELT_MATMUL_ALG_DEFAULT));
  CHECK(cusparseLtMatmulAlgSetAttribute(&p->handle,&p->alg,CUSPARSELT_MATMUL_ALG_CONFIG_ID,&algorithm,sizeof(algorithm)));
  if(attributes&1)CHECK(cusparseLtMatmulAlgSetAttribute(&p->handle,&p->alg,CUSPARSELT_MATMUL_SPLIT_K,&split_k,sizeof(split_k)));
  if(attributes&2)CHECK(cusparseLtMatmulAlgSetAttribute(&p->handle,&p->alg,CUSPARSELT_MATMUL_SPLIT_K_MODE,&split_mode,sizeof(split_mode)));
  if(attributes&4)CHECK(cusparseLtMatmulAlgSetAttribute(&p->handle,&p->alg,CUSPARSELT_MATMUL_SPLIT_K_BUFFERS,&buffers,sizeof(buffers)));
  CHECK(cusparseLtMatmulAlgSetAttribute(&p->handle,&p->alg,CUSPARSELT_MATMUL_SEARCH_ITERATIONS,&iterations,sizeof(iterations)));
  CHECK(cusparseLtMatmulPlanInit(&p->handle,&p->plan,&p->mm,&p->alg));p->p=true;
  CHECK(cusparseLtMatmulGetWorkspace(&p->handle,&p->plan,&p->workspace));
  return q.release();
}
extern "C" size_t search_plan_workspace(void* ptr){return static_cast<SearchPlan*>(ptr)->workspace;}
extern "C" int search_plan_attributes(void* ptr,int* out){
  auto p=static_cast<SearchPlan*>(ptr);
  cusparseLtMatmulAlgAttribute_t keys[]={CUSPARSELT_MATMUL_ALG_CONFIG_ID,CUSPARSELT_MATMUL_ALG_CONFIG_MAX_ID,
    CUSPARSELT_MATMUL_SPLIT_K,CUSPARSELT_MATMUL_SPLIT_K_MODE,CUSPARSELT_MATMUL_SPLIT_K_BUFFERS};
  int valid=0;
  for(int i=0;i<5;i++)if(cusparseLtMatmulAlgGetAttribute(&p->handle,&p->alg,keys[i],out+i,sizeof(int))==CUSPARSE_STATUS_SUCCESS)valid|=1<<i;
  return valid;
}
extern "C" int run_search_plan(void* ptr,void* a,void* b,void* out,void* workspace,float beta,void* stream){
  auto p=static_cast<SearchPlan*>(ptr);float alpha=1.f;auto s=static_cast<cudaStream_t>(stream);
  return int(cusparseLtMatmul(&p->handle,&p->plan,&alpha,a,b,&beta,out,out,workspace,&s,1));
}
extern "C" int autotune_search_plan(void* ptr,void* a,void* b,void* out,void* workspace,void* stream){
  auto p=static_cast<SearchPlan*>(ptr);float alpha=1.f,beta=0.f;auto s=static_cast<cudaStream_t>(stream);
  auto rc=cusparseLtMatmulSearch(&p->handle,&p->plan,&alpha,a,b,&beta,out,out,workspace,&s,1);
  if(rc!=CUSPARSE_STATUS_SUCCESS)return int(rc);
  return int(cusparseLtMatmulGetWorkspace(&p->handle,&p->plan,&p->workspace));
}
extern "C" int destroy_search_plan(void* ptr){delete static_cast<SearchPlan*>(ptr);return 0;}
