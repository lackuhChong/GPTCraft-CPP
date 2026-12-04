#include <android/log.h>
#include <android_native_app_glue.h>
#include <android/input.h>
#include <android/asset_manager.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "GPTCraft", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "GPTCraft", __VA_ARGS__)

namespace {
constexpr int CHUNK_SIZE = 16;
constexpr int CHUNK_RADIUS = 2;
constexpr float PI = 3.1415926535f;
struct V3 { float x,y,z; };
struct Vertex { float p[3]; float c[3]; };
struct Mat4 { float v[16]{}; };
struct Push { Mat4 mvp; };

V3 add(V3 a,V3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
V3 sub(V3 a,V3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
V3 mul(V3 a,float s){return {a.x*s,a.y*s,a.z*s};}
float dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V3 cross(V3 a,V3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
V3 norm(V3 a){float n=std::sqrt(std::max(0.00001f,dot(a,a)));return mul(a,1.0f/n);}

Mat4 identity(){Mat4 m{};m.v[0]=m.v[5]=m.v[10]=m.v[15]=1;return m;}
Mat4 multiply(const Mat4&a,const Mat4&b){
 Mat4 o{};
 for(int c=0;c<4;c++)for(int r=0;r<4;r++)for(int k=0;k<4;k++)o.v[c*4+r]+=a.v[k*4+r]*b.v[c*4+k];
 return o;
}
Mat4 perspective(float fov,float aspect,float nearZ,float farZ){
 Mat4 m{};float f=1.0f/std::tan(fov*0.5f);
 m.v[0]=f/aspect;m.v[5]=-f;
 m.v[10]=farZ/(nearZ-farZ);m.v[11]=-1.0f;
 m.v[14]=(farZ*nearZ)/(nearZ-farZ);return m;
}
Mat4 lookAt(V3 eye,V3 center,V3 up){
 V3 f=norm(sub(center,eye)),s=norm(cross(f,up)),u=cross(s,f);
 Mat4 m=identity();
 m.v[0]=s.x;m.v[4]=s.y;m.v[8]=s.z;
 m.v[1]=u.x;m.v[5]=u.y;m.v[9]=u.z;
 m.v[2]=-f.x;m.v[6]=-f.y;m.v[10]=-f.z;
 m.v[12]=-dot(s,eye);m.v[13]=-dot(u,eye);m.v[14]=dot(f,eye);return m;
}

struct Game {
 android_app* app{};
 VkInstance instance{}; VkSurfaceKHR surface{}; VkPhysicalDevice physical{};
 VkDevice device{}; VkQueue queue{}; uint32_t queueFamily{};
 VkSwapchainKHR swapchain{}; VkFormat format{}; VkExtent2D extent{};
 std::vector<VkImage> images; std::vector<VkImageView> views;
 VkRenderPass renderPass{}; std::vector<VkFramebuffer> framebuffers;
 VkImage depthImage{}; VkDeviceMemory depthMemory{}; VkImageView depthView{}; VkFormat depthFormat{VK_FORMAT_D32_SFLOAT};
 VkCommandPool commandPool{}; std::vector<VkCommandBuffer> commands;
 VkSemaphore imageReady{}; std::vector<VkSemaphore> renderDone; VkFence frameFence{};
 VkBuffer vertexBuffer{}; VkDeviceMemory vertexMemory{}; uint32_t vertexCount{}; VkDeviceSize hudOffset{};
 VkPipelineLayout pipelineLayout{}; VkPipeline pipeline{};
 std::vector<Vertex> vertices;
 int chunkX=999999,chunkZ=999999;
 bool ready=false, minimized=false, dragging=false, moveTouch=false;
 int movePointer=-1, lookPointer=-1;
 float moveX=0,moveY=0,lastLookX=0,lastLookY=0;
 float px=0, pz=0, py=18, verticalSpeed=0, yaw=0.7f,pitch=-0.22f;
 bool jump=false;
 double fps=0; int frames=0;
 std::chrono::steady_clock::time_point fpsStart=std::chrono::steady_clock::now(),lastFrame=fpsStart;
};

void logVk(const char* where,VkResult r){if(r!=VK_SUCCESS)LOGE("%s failed: VkResult %d",where,(int)r);}
uint32_t hashGrid(int x,int z){
 uint32_t h=(uint32_t)x*0x8da6b343u^(uint32_t)z*0xd8163841u;
 h^=h>>13;h*=0x85ebca6bu;h^=h>>16;h*=0xc2b2ae35u;h^=h>>16;return h;
}
float gridRandom(int x,int z){return (hashGrid(x,z)&0x00ffffffu)/16777215.0f;}
float smoothNoise(float t){return t*t*(3.0f-2.0f*t);}
float valueNoise(float x,float z){
 int ix=(int)std::floor(x),iz=(int)std::floor(z);float fx=smoothNoise(x-ix),fz=smoothNoise(z-iz);
 float a=gridRandom(ix,iz),b=gridRandom(ix+1,iz),c=gridRandom(ix,iz+1),d=gridRandom(ix+1,iz+1);
 float top=a+(b-a)*fx,bottom=c+(d-c)*fx;return top+(bottom-top)*fz;
}
uint32_t heightAt(const Game&,int x,int z){
 float broad=valueNoise(x*0.018f,z*0.018f);
 float medium=valueNoise(x*0.055f+31.7f,z*0.055f-18.2f);
 float detail=valueNoise(x*0.14f-9.1f,z*0.14f+42.3f);
 return (uint32_t)std::clamp((int)std::round(3.0f+broad*7.0f+medium*3.0f+detail*1.2f),2,15);
}
float terrainHeight(const Game&g,float x,float z){
 int ix=(int)std::floor(x),iz=(int)std::floor(z);float fx=x-ix,fz=z-iz;
 float a=(float)heightAt(g,ix,iz),b=(float)heightAt(g,ix+1,iz);
 float c=(float)heightAt(g,ix,iz+1),d=(float)heightAt(g,ix+1,iz+1);
 return (a+(b-a)*fx)*(1-fz)+(c+(d-c)*fx)*fz;
}
void pushQuad(Game&g,V3 a,V3 b,V3 c,V3 d,std::array<float,3> color){
 for(V3 p:{a,b,c,a,c,d})g.vertices.push_back({{p.x,p.y,p.z},{color[0],color[1],color[2]}});
}
void buildTerrain(Game&g){
 g.vertices.clear();
 const V3 dirs[6][4]={
  {{0,1,0},{0,1,1},{1,1,1},{1,1,0}},
  {{0,0,0},{1,0,0},{1,0,1},{0,0,1}},
  {{0,0,1},{1,0,1},{1,1,1},{0,1,1}},
  {{1,0,0},{0,0,0},{0,1,0},{1,1,0}},
  {{0,0,0},{0,0,1},{0,1,1},{0,1,0}},
  {{1,0,1},{1,0,0},{1,1,0},{1,1,1}}
 };
 const int originX=(g.chunkX-CHUNK_RADIUS)*CHUNK_SIZE,originZ=(g.chunkZ-CHUNK_RADIUS)*CHUNK_SIZE;
 for(int cz=0;cz<CHUNK_RADIUS*2+1;cz++)for(int cx=0;cx<CHUNK_RADIUS*2+1;cx++){
  int chunkOriginX=originX+cx*CHUNK_SIZE,chunkOriginZ=originZ+cz*CHUNK_SIZE;
  for(int lz=0;lz<CHUNK_SIZE;lz++)for(int lx=0;lx<CHUNK_SIZE;lx++){
   int x=chunkOriginX+lx,z=chunkOriginZ+lz,h=(int)heightAt(g,x,z);
   for(int face=0;face<6;face++){
    if(face==1)continue;
    int nx=x+(face==4?-1:face==5?1:0),nz=z+(face==2?1:face==3?-1:0);
    int neighbor=(int)heightAt(g,nx,nz),firstY=(face==0?h-1:0);
    for(int y=firstY;y<h;y++){
     if(face!=0&&y<neighbor)continue;
     std::array<float,3> color;
     if(face==0)color=h>=12?std::array<float,3>{0.88f,0.89f,0.93f}:std::array<float,3>{0.28f,0.68f,0.25f};
     else if(h>=12)color={0.67f,0.68f,0.72f};
     else if(y==h-1)color={0.48f,0.34f,0.20f};
     else color={0.39f,0.27f,0.17f};
     V3 p[4];for(int i=0;i<4;i++)p[i]={x+dirs[face][i].x,y+dirs[face][i].y,z+dirs[face][i].z};
     pushQuad(g,p[0],p[1],p[2],p[3],color);
    }
   }
  }
 }
 LOGI("Generated terrain around chunk (%d,%d): %zu vertices",g.chunkX,g.chunkZ,g.vertices.size());
}
uint32_t findMemory(Game&g,uint32_t bits,VkMemoryPropertyFlags flags){
 VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(g.physical,&props);
 for(uint32_t i=0;i<props.memoryTypeCount;i++)if((bits&(1u<<i))&&(props.memoryTypes[i].propertyFlags&flags)==flags)return i;
 return UINT32_MAX;
}
bool makeBuffer(Game&g,VkDeviceSize size,VkBufferUsageFlags usage,VkMemoryPropertyFlags props,VkBuffer&buffer,VkDeviceMemory&memory){
 VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;bi.usage=usage;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
 if(vkCreateBuffer(g.device,&bi,nullptr,&buffer)!=VK_SUCCESS)return false;
 VkMemoryRequirements req{};vkGetBufferMemoryRequirements(g.device,buffer,&req);
 uint32_t type=findMemory(g,req.memoryTypeBits,props);if(type==UINT32_MAX){vkDestroyBuffer(g.device,buffer,nullptr);buffer=VK_NULL_HANDLE;return false;}
 VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=type;
 if(vkAllocateMemory(g.device,&ai,nullptr,&memory)!=VK_SUCCESS){vkDestroyBuffer(g.device,buffer,nullptr);buffer=VK_NULL_HANDLE;return false;}
 if(vkBindBufferMemory(g.device,buffer,memory,0)!=VK_SUCCESS){vkFreeMemory(g.device,memory,nullptr);vkDestroyBuffer(g.device,buffer,nullptr);memory=VK_NULL_HANDLE;buffer=VK_NULL_HANDLE;return false;}
 return true;
}
std::vector<uint32_t> loadShader(Game&g,const char*name){
 AAsset* a=AAssetManager_open(g.app->activity->assetManager,name,AASSET_MODE_BUFFER);
 if(!a)return {};
 size_t n=AAsset_getLength(a);std::vector<uint32_t> data((n+3)/4);
 int read=AAsset_read(a,data.data(),n);AAsset_close(a);
 if(read!=(int)n)return {};return data;
}
bool createShaderModule(Game&g,const char*name,VkShaderModule&module){
 auto code=loadShader(g,name);if(code.empty())return false;
 VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};ci.codeSize=code.size()*4;ci.pCode=code.data();
 return vkCreateShaderModule(g.device,&ci,nullptr,&module)==VK_SUCCESS;
}

bool createInstance(Game&g){
 const char* exts[]={VK_KHR_SURFACE_EXTENSION_NAME,VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
 VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.pApplicationName="GPTCraft";app.apiVersion=VK_API_VERSION_1_0;
 VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&app;ci.enabledExtensionCount=2;ci.ppEnabledExtensionNames=exts;
 if(vkCreateInstance(&ci,nullptr,&g.instance)!=VK_SUCCESS)return false;
 VkAndroidSurfaceCreateInfoKHR si{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};si.window=g.app->window;
 return vkCreateAndroidSurfaceKHR(g.instance,&si,nullptr,&g.surface)==VK_SUCCESS;
}
bool chooseDevice(Game&g){
 uint32_t count=0;vkEnumeratePhysicalDevices(g.instance,&count,nullptr);if(!count)return false;
 std::vector<VkPhysicalDevice> ds(count);vkEnumeratePhysicalDevices(g.instance,&count,ds.data());
 for(auto d:ds){
  uint32_t n=0;vkGetPhysicalDeviceQueueFamilyProperties(d,&n,nullptr);std::vector<VkQueueFamilyProperties> q(n);vkGetPhysicalDeviceQueueFamilyProperties(d,&n,q.data());
  for(uint32_t i=0;i<n;i++){VkBool32 present=VK_FALSE;vkGetPhysicalDeviceSurfaceSupportKHR(d,i,g.surface,&present);
   if((q[i].queueFlags&VK_QUEUE_GRAPHICS_BIT)&&present){g.physical=d;g.queueFamily=i;return true;}}
 }
 return false;
}
bool createDevice(Game&g){
 float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=g.queueFamily;qi.queueCount=1;qi.pQueuePriorities=&priority;
 const char* ext[]={VK_KHR_SWAPCHAIN_EXTENSION_NAME};
 VkPhysicalDeviceFeatures features{};
 VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};ci.queueCreateInfoCount=1;ci.pQueueCreateInfos=&qi;ci.enabledExtensionCount=1;ci.ppEnabledExtensionNames=ext;ci.pEnabledFeatures=&features;
 if(vkCreateDevice(g.physical,&ci,nullptr,&g.device)!=VK_SUCCESS)return false;
 vkGetDeviceQueue(g.device,g.queueFamily,0,&g.queue);return true;
}
bool createSwapchain(Game&g){
 VkSurfaceCapabilitiesKHR caps{};if(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(g.physical,g.surface,&caps)!=VK_SUCCESS)return false;
 uint32_t n=0;vkGetPhysicalDeviceSurfaceFormatsKHR(g.physical,g.surface,&n,nullptr);if(!n)return false;
 std::vector<VkSurfaceFormatKHR> fs(n);vkGetPhysicalDeviceSurfaceFormatsKHR(g.physical,g.surface,&n,fs.data());
 VkSurfaceFormatKHR chosen=fs[0];for(auto f:fs)if(f.format==VK_FORMAT_B8G8R8A8_UNORM||f.format==VK_FORMAT_R8G8B8A8_UNORM){chosen=f;break;}
 g.format=chosen.format;
 g.extent=caps.currentExtent;
 if(g.extent.width==UINT32_MAX){g.extent.width=std::clamp((uint32_t)ANativeWindow_getWidth(g.app->window),caps.minImageExtent.width,caps.maxImageExtent.width);g.extent.height=std::clamp((uint32_t)ANativeWindow_getHeight(g.app->window),caps.minImageExtent.height,caps.maxImageExtent.height);}
 uint32_t imageCount=std::max(caps.minImageCount+1,2u);if(caps.maxImageCount&&imageCount>caps.maxImageCount)imageCount=caps.maxImageCount;
 VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};ci.surface=g.surface;ci.minImageCount=imageCount;ci.imageFormat=chosen.format;ci.imageColorSpace=chosen.colorSpace;ci.imageExtent=g.extent;ci.imageArrayLayers=1;ci.imageUsage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;ci.imageSharingMode=VK_SHARING_MODE_EXCLUSIVE;ci.preTransform=caps.currentTransform;ci.compositeAlpha=VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;ci.presentMode=VK_PRESENT_MODE_FIFO_KHR;ci.clipped=VK_TRUE;
 if(vkCreateSwapchainKHR(g.device,&ci,nullptr,&g.swapchain)!=VK_SUCCESS)return false;
 vkGetSwapchainImagesKHR(g.device,g.swapchain,&imageCount,nullptr);g.images.resize(imageCount);vkGetSwapchainImagesKHR(g.device,g.swapchain,&imageCount,g.images.data());
 g.views.resize(imageCount);
 for(size_t i=0;i<g.images.size();i++){VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};vi.image=g.images[i];vi.viewType=VK_IMAGE_VIEW_TYPE_2D;vi.format=g.format;vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};if(vkCreateImageView(g.device,&vi,nullptr,&g.views[i])!=VK_SUCCESS)return false;}
 return true;
}
bool createDepthResources(Game&g){
 const VkFormat candidates[]={VK_FORMAT_D32_SFLOAT,VK_FORMAT_D16_UNORM};
 g.depthFormat=VK_FORMAT_UNDEFINED;
 for(VkFormat candidate:candidates){VkFormatProperties props{};vkGetPhysicalDeviceFormatProperties(g.physical,candidate,&props);if(props.optimalTilingFeatures&VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT){g.depthFormat=candidate;break;}}
 if(g.depthFormat==VK_FORMAT_UNDEFINED)return false;
 VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};ii.imageType=VK_IMAGE_TYPE_2D;ii.format=g.depthFormat;
 ii.extent={g.extent.width,g.extent.height,1};ii.mipLevels=1;ii.arrayLayers=1;ii.samples=VK_SAMPLE_COUNT_1_BIT;
 ii.tiling=VK_IMAGE_TILING_OPTIMAL;ii.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;ii.sharingMode=VK_SHARING_MODE_EXCLUSIVE;ii.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
 if(vkCreateImage(g.device,&ii,nullptr,&g.depthImage)!=VK_SUCCESS)return false;
 VkMemoryRequirements req{};vkGetImageMemoryRequirements(g.device,g.depthImage,&req);
 uint32_t type=findMemory(g,req.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);if(type==UINT32_MAX)return false;
 VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=type;
 if(vkAllocateMemory(g.device,&ai,nullptr,&g.depthMemory)!=VK_SUCCESS)return false;
 if(vkBindImageMemory(g.device,g.depthImage,g.depthMemory,0)!=VK_SUCCESS)return false;
 VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};vi.image=g.depthImage;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;vi.format=g.depthFormat;
 vi.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
 return vkCreateImageView(g.device,&vi,nullptr,&g.depthView)==VK_SUCCESS;
}
bool createRenderPass(Game&g){
 std::array<VkAttachmentDescription,2> attachments{};
 auto& color=attachments[0];color.format=g.format;color.samples=VK_SAMPLE_COUNT_1_BIT;color.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;color.storeOp=VK_ATTACHMENT_STORE_OP_STORE;color.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;color.finalLayout=VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
 auto& depth=attachments[1];depth.format=g.depthFormat;depth.samples=VK_SAMPLE_COUNT_1_BIT;depth.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;depth.storeOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;depth.stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE;depth.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;depth.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;depth.finalLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
 VkAttachmentReference ref{0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},depthRef{1,VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
 VkSubpassDescription sub{};sub.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;sub.colorAttachmentCount=1;sub.pColorAttachments=&ref;sub.pDepthStencilAttachment=&depthRef;
 VkSubpassDependency dep{};dep.srcSubpass=VK_SUBPASS_EXTERNAL;dep.dstSubpass=0;dep.srcStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;dep.dstStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;dep.dstAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
 VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};ci.attachmentCount=(uint32_t)attachments.size();ci.pAttachments=attachments.data();ci.subpassCount=1;ci.pSubpasses=&sub;ci.dependencyCount=1;ci.pDependencies=&dep;
 return vkCreateRenderPass(g.device,&ci,nullptr,&g.renderPass)==VK_SUCCESS;
}
bool createPipeline(Game&g){
 VkShaderModule vs{},fs{};if(!createShaderModule(g,"terrain.vert.spv",vs)||!createShaderModule(g,"terrain.frag.spv",fs))return false;
 VkPipelineShaderStageCreateInfo stages[2]{};stages[0]={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=vs;stages[0].pName="main";stages[1]={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=fs;stages[1].pName="main";
 VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
 VkVertexInputAttributeDescription attrs[2]={{0,0,VK_FORMAT_R32G32B32_SFLOAT,0},{1,0,VK_FORMAT_R32G32B32_SFLOAT,12}};
 VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};vi.vertexBindingDescriptionCount=1;vi.pVertexBindingDescriptions=&binding;vi.vertexAttributeDescriptionCount=2;vi.pVertexAttributeDescriptions=attrs;
 VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
 VkViewport viewport{0,0,(float)g.extent.width,(float)g.extent.height,0,1};VkRect2D scissor{{0,0},g.extent};
 VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};vp.viewportCount=1;vp.pViewports=&viewport;vp.scissorCount=1;vp.pScissors=&scissor;
 VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};rs.polygonMode=VK_POLYGON_MODE_FILL;rs.cullMode=VK_CULL_MODE_NONE;rs.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;rs.lineWidth=1;
 VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
 VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};ds.depthTestEnable=VK_TRUE;ds.depthWriteEnable=VK_TRUE;ds.depthCompareOp=VK_COMPARE_OP_LESS_OR_EQUAL;ds.maxDepthBounds=1.0f;
 VkPipelineColorBlendAttachmentState blend{};blend.colorWriteMask=0xf;
 VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};cb.attachmentCount=1;cb.pAttachments=&blend;
 VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(Push)};
 VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.pushConstantRangeCount=1;li.pPushConstantRanges=&range;
 if(vkCreatePipelineLayout(g.device,&li,nullptr,&g.pipelineLayout)!=VK_SUCCESS)return false;
 VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};pi.stageCount=2;pi.pStages=stages;pi.pVertexInputState=&vi;pi.pInputAssemblyState=&ia;pi.pViewportState=&vp;pi.pRasterizationState=&rs;pi.pMultisampleState=&ms;pi.pDepthStencilState=&ds;pi.pColorBlendState=&cb;pi.layout=g.pipelineLayout;pi.renderPass=g.renderPass;pi.subpass=0;
 VkResult result=vkCreateGraphicsPipelines(g.device,VK_NULL_HANDLE,1,&pi,nullptr,&g.pipeline);
 vkDestroyShaderModule(g.device,vs,nullptr);vkDestroyShaderModule(g.device,fs,nullptr);
 return result==VK_SUCCESS;
}
bool createFramebuffers(Game&g){
 for(auto view:g.views){VkImageView attachments[]={view,g.depthView};VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};ci.renderPass=g.renderPass;ci.attachmentCount=2;ci.pAttachments=attachments;ci.width=g.extent.width;ci.height=g.extent.height;ci.layers=1;VkFramebuffer fb{};if(vkCreateFramebuffer(g.device,&ci,nullptr,&fb)!=VK_SUCCESS)return false;g.framebuffers.push_back(fb);}
 return true;
}
bool uploadVertices(Game&g){
 VkDeviceSize size=g.vertices.size()*sizeof(Vertex);if(!size)return false;
 g.hudOffset=size; VkDeviceSize capacity=size+512*1024;
 if(!makeBuffer(g,capacity,VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,g.vertexBuffer,g.vertexMemory))return false;
 void* mapped=nullptr;if(vkMapMemory(g.device,g.vertexMemory,0,capacity,0,&mapped)!=VK_SUCCESS)return false;
 std::memcpy(mapped,g.vertices.data(),(size_t)size);vkUnmapMemory(g.device,g.vertexMemory);g.vertexCount=(uint32_t)g.vertices.size();return true;
}
bool refreshTerrain(Game&g){
 if(!g.ready||!g.device)return false;
 int cx=(int)std::floor(g.px/(float)CHUNK_SIZE),cz=(int)std::floor(g.pz/(float)CHUNK_SIZE);
 if(cx==g.chunkX&&cz==g.chunkZ)return true;
 if(vkDeviceWaitIdle(g.device)!=VK_SUCCESS){LOGE("Could not wait for GPU before terrain streaming");return false;}
 const int oldX=g.chunkX,oldZ=g.chunkZ;VkBuffer oldBuffer=g.vertexBuffer;VkDeviceMemory oldMemory=g.vertexMemory;
 g.chunkX=cx;g.chunkZ=cz;buildTerrain(g);g.vertexBuffer=VK_NULL_HANDLE;g.vertexMemory=VK_NULL_HANDLE;
 if(!uploadVertices(g)){
  LOGE("Terrain chunk upload failed; keeping previous terrain mesh");
  if(g.vertexBuffer)vkDestroyBuffer(g.device,g.vertexBuffer,nullptr);if(g.vertexMemory)vkFreeMemory(g.device,g.vertexMemory,nullptr);
  g.vertexBuffer=oldBuffer;g.vertexMemory=oldMemory;g.chunkX=oldX;g.chunkZ=oldZ;return false;
 }
 if(oldBuffer)vkDestroyBuffer(g.device,oldBuffer,nullptr);if(oldMemory)vkFreeMemory(g.device,oldMemory,nullptr);
 return true;
}
bool createCommands(Game&g){
 VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=g.queueFamily;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
 if(vkCreateCommandPool(g.device,&pi,nullptr,&g.commandPool)!=VK_SUCCESS)return false;
 g.commands.resize(g.images.size());VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=g.commandPool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=(uint32_t)g.commands.size();
 if(vkAllocateCommandBuffers(g.device,&ai,g.commands.data())!=VK_SUCCESS)return false;
 VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};if(vkCreateSemaphore(g.device,&si,nullptr,&g.imageReady)!=VK_SUCCESS)return false;
 g.renderDone.resize(g.images.size());for(auto& semaphore:g.renderDone)if(vkCreateSemaphore(g.device,&si,nullptr,&semaphore)!=VK_SUCCESS)return false;
 VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};fi.flags=VK_FENCE_CREATE_SIGNALED_BIT;return vkCreateFence(g.device,&fi,nullptr,&g.frameFence)==VK_SUCCESS;
}
bool initGraphics(Game&g){
 if(!createInstance(g)){LOGE("Vulkan init: instance or Android surface creation failed");return false;}
 if(!chooseDevice(g)){LOGE("Vulkan init: no graphics/presentation queue found");return false;}
 if(!createDevice(g)){LOGE("Vulkan init: logical device creation failed");return false;}
 if(!createSwapchain(g)){LOGE("Vulkan init: swapchain creation failed");return false;}
 if(!createDepthResources(g)){LOGE("Vulkan init: no supported depth attachment format");return false;}
 if(!createRenderPass(g)){LOGE("Vulkan init: render pass creation failed");return false;}
 if(!createPipeline(g)){LOGE("Vulkan init: shader or graphics pipeline creation failed");return false;}
 if(!createFramebuffers(g)){LOGE("Vulkan init: framebuffer creation failed");return false;}
 if(!uploadVertices(g)){LOGE("Vulkan init: terrain vertex buffer upload failed");return false;}
 if(!createCommands(g)){LOGE("Vulkan init: command buffers or synchronization objects failed");return false;}
 g.ready=true;LOGI("Vulkan renderer initialized %ux%u",g.extent.width,g.extent.height);return true;
}
void cleanup(Game&g){
 if(g.device)vkDeviceWaitIdle(g.device);
 if(g.device){if(g.frameFence)vkDestroyFence(g.device,g.frameFence,nullptr);if(g.imageReady)vkDestroySemaphore(g.device,g.imageReady,nullptr);for(auto semaphore:g.renderDone)if(semaphore)vkDestroySemaphore(g.device,semaphore,nullptr);
  if(g.commandPool)vkDestroyCommandPool(g.device,g.commandPool,nullptr);
  if(g.vertexBuffer)vkDestroyBuffer(g.device,g.vertexBuffer,nullptr);if(g.vertexMemory)vkFreeMemory(g.device,g.vertexMemory,nullptr);
  for(auto f:g.framebuffers)vkDestroyFramebuffer(g.device,f,nullptr);if(g.pipeline)vkDestroyPipeline(g.device,g.pipeline,nullptr);if(g.pipelineLayout)vkDestroyPipelineLayout(g.device,g.pipelineLayout,nullptr);if(g.renderPass)vkDestroyRenderPass(g.device,g.renderPass,nullptr);
  for(auto v:g.views)vkDestroyImageView(g.device,v,nullptr);if(g.depthView)vkDestroyImageView(g.device,g.depthView,nullptr);if(g.depthImage)vkDestroyImage(g.device,g.depthImage,nullptr);if(g.depthMemory)vkFreeMemory(g.device,g.depthMemory,nullptr);if(g.swapchain)vkDestroySwapchainKHR(g.device,g.swapchain,nullptr);vkDestroyDevice(g.device,nullptr);}
 if(g.surface&&g.instance)vkDestroySurfaceKHR(g.instance,g.surface,nullptr);if(g.instance)vkDestroyInstance(g.instance,nullptr);
 g.ready=false;g.instance=VK_NULL_HANDLE;g.surface=VK_NULL_HANDLE;g.physical=VK_NULL_HANDLE;g.device=VK_NULL_HANDLE;g.queue=VK_NULL_HANDLE;g.swapchain=VK_NULL_HANDLE;g.renderPass=VK_NULL_HANDLE;g.commandPool=VK_NULL_HANDLE;g.imageReady=VK_NULL_HANDLE;g.renderDone.clear();g.frameFence=VK_NULL_HANDLE;g.vertexBuffer=VK_NULL_HANDLE;g.vertexMemory=VK_NULL_HANDLE;g.pipelineLayout=VK_NULL_HANDLE;g.pipeline=VK_NULL_HANDLE;g.depthImage=VK_NULL_HANDLE;g.depthMemory=VK_NULL_HANDLE;g.depthView=VK_NULL_HANDLE;g.images.clear();g.views.clear();g.framebuffers.clear();g.commands.clear();
}

void addRect(std::vector<Vertex>&v,float x,float y,float w,float h,std::array<float,3> c){
 auto pt=[&](float a,float b){return Vertex{{a,b,0},{c[0],c[1],c[2]}};};
 v.push_back(pt(x,y));v.push_back(pt(x+w,y));v.push_back(pt(x+w,y+h));
 v.push_back(pt(x,y));v.push_back(pt(x+w,y+h));v.push_back(pt(x,y+h));
}
void addCircle(std::vector<Vertex>&v,float cx,float cy,float rx,float ry,std::array<float,3> c){
 for(int i=0;i<32;i++){float a=i*2*PI/32,b=(i+1)*2*PI/32;
  Vertex center{{cx,cy,0},{c[0],c[1],c[2]}},p1{{cx+std::cos(a)*rx,cy+std::sin(a)*ry,0},{c[0],c[1],c[2]}},p2{{cx+std::cos(b)*rx,cy+std::sin(b)*ry,0},{c[0],c[1],c[2]}};
  v.push_back(center);v.push_back(p1);v.push_back(p2);
 }}
void addText(std::vector<Vertex>&v,const std::string&s,float x,float y,float scale,std::array<float,3>c){
 // Compact 3x5 glyphs for the HUD digits and a few labels.
 const char* glyphs[10]={"111101101101111","010110010010111","111001111100111","111001111001111","101101111001001","111100111001111","111100111101111","111001001001001","111101111101111","111101111001111"};
 float ox=x;
 for(char ch:s){if(ch==' '){x+=4*scale;continue;}if(ch>='0'&&ch<='9'){const char*p=glyphs[ch-'0'];for(int i=0;i<15;i++)if(p[i]=='1')addRect(v,x+(i%3)*scale,y+(i/3)*scale,scale,scale,c);}
  else if(ch=='F'){addRect(v,x,y,scale,5*scale,c);addRect(v,x,y,3*scale,scale,c);addRect(v,x,y+2*scale,2.5f*scale,scale,c);}
  else if(ch=='P'){addRect(v,x,y,scale,5*scale,c);addRect(v,x,y,3*scale,scale,c);addRect(v,x+2*scale,y,scale,2.5f*scale,c);addRect(v,x,y+2*scale,3*scale,scale,c);}
  else if(ch=='S'){addRect(v,x,y,3*scale,scale,c);addRect(v,x,y,scale,2.5f*scale,c);addRect(v,x,y+2*scale,3*scale,scale,c);addRect(v,x+2*scale,y+2*scale,scale,3*scale,c);addRect(v,x,y+4*scale,3*scale,scale,c);}
  else if(ch=='J'){addRect(v,x+2*scale,y,scale,4*scale,c);addRect(v,x,y+4*scale,3*scale,scale,c);}
  else if(ch=='U'){addRect(v,x,y,scale,5*scale,c);addRect(v,x+2*scale,y,scale,5*scale,c);addRect(v,x,y+4*scale,3*scale,scale,c);}
  else if(ch=='M'){addRect(v,x,y,scale,5*scale,c);addRect(v,x+2*scale,y,scale,5*scale,c);addRect(v,x+scale,y+scale,scale,scale,c);}
  else if(ch=='O'){addRect(v,x,y,3*scale,scale,c);addRect(v,x,y+4*scale,3*scale,scale,c);addRect(v,x,y,scale,5*scale,c);addRect(v,x+2*scale,y,scale,5*scale,c);}
  else if(ch=='V'){addRect(v,x,y,scale,4*scale,c);addRect(v,x+2*scale,y,scale,4*scale,c);addRect(v,x+scale,y+4*scale,scale,scale,c);}
  else if(ch=='E'){addRect(v,x,y,scale,5*scale,c);addRect(v,x,y,3*scale,scale,c);addRect(v,x,y+2*scale,2.5f*scale,scale,c);addRect(v,x,y+4*scale,3*scale,scale,c);}
  else if(ch==' '){} x+=4*scale;
 }
 (void)ox;
}
std::vector<Vertex> hud(Game&g){
 std::vector<Vertex> v;float w=(float)g.extent.width,h=(float)g.extent.height;
 auto nx=[&](float x){return x/w*2-1;};auto ny=[&](float y){return y/h*2-1;};
 auto rect=[&](float x,float y,float rw,float rh,std::array<float,3>c){addRect(v,nx(x),ny(y),rw/w*2,rh/h*2,c);};
 auto circle=[&](float x,float y,float r,std::array<float,3>c){addCircle(v,nx(x),ny(y),r/w*2,r/h*2,c);};
 const float r=std::min(w,h)*0.105f,leftX=r*1.55f,controlY=h-r*1.55f,rightX=w-r*1.55f,jumpY=h-r*4.15f;
 circle(leftX,controlY,r,{0.08f,0.12f,0.16f});circle(leftX,controlY,r*0.88f,{0.28f,0.34f,0.38f});
 circle(leftX+g.moveX*r*0.42f,controlY+g.moveY*r*0.42f,r*0.38f,{0.78f,0.84f,0.88f});
 circle(rightX,controlY,r*0.82f,{0.10f,0.15f,0.20f});circle(rightX,controlY,r*0.70f,{0.28f,0.36f,0.42f});
 circle(rightX,controlY,r*0.25f,{0.82f,0.88f,0.92f});
 circle(rightX,jumpY,r*0.58f,{0.18f,0.28f,0.35f});circle(rightX,jumpY,r*0.43f,{0.72f,0.82f,0.88f});
 // Crosshair.
 rect(w*0.5f-1,h*0.5f-8,2,16,{0.95f,0.95f,0.95f});rect(w*0.5f-8,h*0.5f-1,16,2,{0.95f,0.95f,0.95f});
 // FPS background and compact digit display.
 rect(12,12,86,25,{0.02f,0.08f,0.12f});std::string f="FPS "+std::to_string((int)g.fps);
 addText(v,f,nx(20),ny(20),2.2f/w*2,{0.9f,1.0f,0.9f});
 return v;
}

void updatePlayer(Game&g,float dt){
 dt=std::clamp(dt,0.0f,0.05f);
 float forward=-g.moveY,right=g.moveX;
 float sy=std::sin(g.yaw),cy=std::cos(g.yaw);
 float dx=(sy*forward+cy*right)*5.0f*dt;
 float dz=(cy*forward-sy*right)*5.0f*dt;
 float nx=g.px+dx,nz=g.pz+dz;
 // Axis-separated height collision prevents the player from walking through steep block faces.
 if(std::abs(terrainHeight(g,nx,g.pz)-terrainHeight(g,g.px,g.pz))<1.05f)g.px=nx;
 if(std::abs(terrainHeight(g,g.px,nz)-terrainHeight(g,g.px,g.pz))<1.05f)g.pz=nz;
 float ground=terrainHeight(g,g.px,g.pz)+1.65f;
 if(g.jump&&g.py<=ground+0.03f){g.verticalSpeed=6.0f;g.jump=false;}
 g.verticalSpeed-=18.0f*dt;g.py+=g.verticalSpeed*dt;
 if(g.py<ground){g.py=ground;g.verticalSpeed=0;}
}
bool recordFrame(Game&g,uint32_t index){
 VkCommandBuffer cmd=g.commands[index];
 if(vkResetCommandBuffer(cmd,0)!=VK_SUCCESS){LOGE("Vulkan: command buffer reset failed");return false;}
 VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
 if(vkBeginCommandBuffer(cmd,&bi)!=VK_SUCCESS){LOGE("Vulkan: command buffer begin failed");return false;}
 VkClearValue clears[2]{};clears[0].color={{0.38f,0.70f,0.94f,1.0f}};clears[1].depthStencil={1.0f,0};
 VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};rp.renderPass=g.renderPass;rp.framebuffer=g.framebuffers[index];rp.renderArea={{0,0},g.extent};rp.clearValueCount=2;rp.pClearValues=clears;
 vkCmdBeginRenderPass(cmd,&rp,VK_SUBPASS_CONTENTS_INLINE);vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.pipeline);
 VkDeviceSize offset=0;vkCmdBindVertexBuffers(cmd,0,1,&g.vertexBuffer,&offset);
 V3 eye{g.px,g.py,g.pz};V3 dir{std::sin(g.yaw)*std::cos(g.pitch),std::sin(g.pitch),std::cos(g.yaw)*std::cos(g.pitch)};
 Mat4 proj=perspective(70.0f*PI/180.0f,(float)g.extent.width/(float)g.extent.height,0.1f,100.0f);
 Push push{multiply(proj,lookAt(eye,add(eye,dir),{0,1,0}))};
 vkCmdPushConstants(cmd,g.pipelineLayout,VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(Push),&push);
 vkCmdDraw(cmd,g.vertexCount,1,0,0);
 auto ui=hud(g);
 VkDeviceSize uiBytes=ui.size()*sizeof(Vertex);
 if(uiBytes<=512*1024){
  void* ptr=nullptr;
  if(vkMapMemory(g.device,g.vertexMemory,0,g.hudOffset+uiBytes,0,&ptr)==VK_SUCCESS){
   std::memcpy(static_cast<char*>(ptr)+g.hudOffset,ui.data(),(size_t)uiBytes);vkUnmapMemory(g.device,g.vertexMemory);
   VkDeviceSize uiOffset=g.hudOffset;vkCmdBindVertexBuffers(cmd,0,1,&g.vertexBuffer,&uiOffset);
   Push ortho{identity()};vkCmdPushConstants(cmd,g.pipelineLayout,VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(Push),&ortho);
   vkCmdDraw(cmd,(uint32_t)ui.size(),1,0,0);
  }
 }
 vkCmdEndRenderPass(cmd);
 if(vkEndCommandBuffer(cmd)!=VK_SUCCESS){LOGE("Vulkan: command buffer end failed");return false;}
 return true;
}
void restartGraphics(Game&g){
 cleanup(g);
 if(g.app&&g.app->window&&!initGraphics(g)){LOGE("Vulkan renderer restart failed");cleanup(g);}
}
void render(Game&g){
 if(!g.ready||g.minimized)return;
 VkResult waited=vkWaitForFences(g.device,1,&g.frameFence,VK_TRUE,UINT64_MAX);
 if(waited!=VK_SUCCESS){logVk("frame fence wait",waited);restartGraphics(g);return;}
 uint32_t index=0;VkResult a=vkAcquireNextImageKHR(g.device,g.swapchain,UINT64_MAX,g.imageReady,VK_NULL_HANDLE,&index);
 if(a==VK_ERROR_OUT_OF_DATE_KHR){restartGraphics(g);return;}if(a!=VK_SUCCESS&&a!=VK_SUBOPTIMAL_KHR){logVk("acquire",a);restartGraphics(g);return;}
 if(!recordFrame(g,index)){restartGraphics(g);return;}
 VkResult reset=vkResetFences(g.device,1,&g.frameFence);if(reset!=VK_SUCCESS){logVk("frame fence reset",reset);restartGraphics(g);return;}
 VkPipelineStageFlags stage=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
 VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.waitSemaphoreCount=1;si.pWaitSemaphores=&g.imageReady;si.pWaitDstStageMask=&stage;si.commandBufferCount=1;si.pCommandBuffers=&g.commands[index];VkSemaphore done=g.renderDone[index];si.signalSemaphoreCount=1;si.pSignalSemaphores=&done;
 VkResult submit=vkQueueSubmit(g.queue,1,&si,g.frameFence);if(submit!=VK_SUCCESS){logVk("queue submit",submit);restartGraphics(g);return;}
 VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};pi.waitSemaphoreCount=1;pi.pWaitSemaphores=&done;pi.swapchainCount=1;pi.pSwapchains=&g.swapchain;pi.pImageIndices=&index;
 VkResult p=vkQueuePresentKHR(g.queue,&pi);if(p==VK_SUBOPTIMAL_KHR||p==VK_ERROR_OUT_OF_DATE_KHR){restartGraphics(g);return;}if(p!=VK_SUCCESS){logVk("present",p);restartGraphics(g);}
}

int32_t inputEvent(android_app*app,AInputEvent*event){
 Game*g=(Game*)app->userData;if(!g)return 0;
 if(AInputEvent_getType(event)!=AINPUT_EVENT_TYPE_MOTION)return 0;
 int action=AMotionEvent_getAction(event),masked=action&AMOTION_EVENT_ACTION_MASK;
 float w=(float)std::max(1,ANativeWindow_getWidth(app->window)),h=(float)std::max(1,ANativeWindow_getHeight(app->window));
 const float r=std::min(w,h)*0.105f,leftX=r*1.55f,controlY=h-r*1.55f,rightX=w-r*1.55f,jumpY=h-r*4.15f;
 auto distance=[](float ax,float ay,float bx,float by){float dx=ax-bx,dy=ay-by;return std::sqrt(dx*dx+dy*dy);};
 if(masked==AMOTION_EVENT_ACTION_DOWN||masked==AMOTION_EVENT_ACTION_POINTER_DOWN){
  int index=(action&AMOTION_EVENT_ACTION_POINTER_INDEX_MASK)>>AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
  float x=AMotionEvent_getX(event,index),y=AMotionEvent_getY(event,index);int id=AMotionEvent_getPointerId(event,index);
  if(distance(x,y,rightX,jumpY)<r*0.78f&&g->py<=terrainHeight(*g,g->px,g->pz)+1.70f){g->jump=true;}
  else if(x<w*0.48f&&y>h*0.50f&&g->movePointer<0){g->movePointer=id;g->moveTouch=true;g->moveX=std::clamp((x-leftX)/r,-1.0f,1.0f);g->moveY=std::clamp((y-controlY)/r,-1.0f,1.0f);}
  else if(x>=w*0.48f&&y>h*0.50f&&g->lookPointer<0){g->lookPointer=id;g->lastLookX=x;g->lastLookY=y;}
 }else if(masked==AMOTION_EVENT_ACTION_MOVE){
  float sensitivity=2.5f/std::max(1.0f,std::min(w,h));
  for(size_t i=0;i<AMotionEvent_getPointerCount(event);i++){
   int id=AMotionEvent_getPointerId(event,(size_t)i);float tx=AMotionEvent_getX(event,(size_t)i),ty=AMotionEvent_getY(event,(size_t)i);
   if(id==g->movePointer){g->moveX=std::clamp((tx-leftX)/r,-1.0f,1.0f);g->moveY=std::clamp((ty-controlY)/r,-1.0f,1.0f);}
   if(id==g->lookPointer){g->yaw+=(tx-g->lastLookX)*sensitivity;g->pitch=std::clamp(g->pitch-(ty-g->lastLookY)*sensitivity,-1.35f,1.35f);g->lastLookX=tx;g->lastLookY=ty;}
  }
 }else if(masked==AMOTION_EVENT_ACTION_CANCEL){g->movePointer=-1;g->lookPointer=-1;g->moveX=g->moveY=0;g->moveTouch=false;}
 else if(masked==AMOTION_EVENT_ACTION_UP||masked==AMOTION_EVENT_ACTION_POINTER_UP){
  int index=(action&AMOTION_EVENT_ACTION_POINTER_INDEX_MASK)>>AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;int id=AMotionEvent_getPointerId(event,index);
  if(id==g->movePointer){g->movePointer=-1;g->moveX=g->moveY=0;g->moveTouch=false;}
  if(id==g->lookPointer)g->lookPointer=-1;
 }
 return 1;
}
void appCommand(android_app*app,int32_t cmd){
 Game*g=(Game*)app->userData;if(!g)return;
 if(cmd==APP_CMD_INIT_WINDOW&&app->window){g->minimized=false;if(!g->ready){g->chunkX=(int)std::floor(g->px/(float)CHUNK_SIZE);g->chunkZ=(int)std::floor(g->pz/(float)CHUNK_SIZE);buildTerrain(*g);if(!initGraphics(*g)){LOGE("Could not start Vulkan renderer");cleanup(*g);}}}
 else if(cmd==APP_CMD_TERM_WINDOW){if(g->ready)cleanup(*g);g->minimized=true;}
 else if(cmd==APP_CMD_LOST_FOCUS){g->moveX=g->moveY=0;}
}
} // namespace

void android_main(android_app*app){
 app_dummy();Game game;game.app=app;app->userData=&game;app->onAppCmd=appCommand;app->onInputEvent=inputEvent;
 while(!app->destroyRequested){
  int ident;android_poll_source*source=nullptr;
  while((ident=ALooper_pollOnce(game.ready?0:100,nullptr,nullptr,(void**)&source))>=0){if(source)source->process(app,source);source=nullptr;if(app->destroyRequested)break;}
  if(app->destroyRequested)break;
  auto now=std::chrono::steady_clock::now();float dt=std::chrono::duration<float>(now-game.lastFrame).count();game.lastFrame=now;
  updatePlayer(game,dt);
  if(game.ready){refreshTerrain(game);render(game);game.frames++;double elapsed=std::chrono::duration<double>(now-game.fpsStart).count();if(elapsed>=0.5){game.fps=game.frames/elapsed;game.frames=0;game.fpsStart=now;}}
 }
 cleanup(game);
}
