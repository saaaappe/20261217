// Native JPEG 4:4:4 coding and quantized AC readout. Called by measure_ac.py.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <jpeglib.h>

using Pixels = std::vector<unsigned char>;
using Coeffs = std::vector<JCOEF>;

// Ignore partial 256x256 cells only when tallying changes. Encode the full image.
Coeffs encode(const Pixels &base, const Pixels &sr, int w, int h, int q,
              float a, unsigned long &length) {
    Pixels y(base.size());
    for (size_t i=0; i<y.size(); ++i) {
        float v = base[i] + a * (int(sr[i]) - int(base[i]));
        y[i] = (unsigned char)std::nearbyint(v);
    }
    jpeg_error_mgr err;
    jpeg_compress_struct en{};
    en.err=jpeg_std_error(&err);
    jpeg_create_compress(&en);
    unsigned char *buf=nullptr;
    length=0;
    jpeg_mem_dest(&en,&buf,&length);
    en.image_width=w; en.image_height=h; en.input_components=3; en.in_color_space=JCS_RGB;
    jpeg_set_defaults(&en);
    jpeg_set_quality(&en,q,TRUE);
    for (int k=0; k<3; ++k) en.comp_info[k].h_samp_factor=en.comp_info[k].v_samp_factor=1;
    en.optimize_coding=FALSE;
    jpeg_start_compress(&en,TRUE);
    while (en.next_scanline<en.image_height) {
        JSAMPROW row=y.data()+3*w*en.next_scanline;
        jpeg_write_scanlines(&en,&row,1);
    }
    jpeg_finish_compress(&en);
    jpeg_destroy_compress(&en);

    jpeg_decompress_struct dc{};
    dc.err=jpeg_std_error(&err);
    jpeg_create_decompress(&dc);
    jpeg_mem_src(&dc,buf,length);
    jpeg_read_header(&dc,TRUE);
    auto arr=jpeg_read_coefficients(&dc);
    Coeffs ac;
    ac.reserve((w/256)*(h/256)*32*32*63);
    for(int row=0; row<(h/256)*32; ++row) {
        auto co=dc.mem->access_virt_barray((j_common_ptr)&dc,arr[0],row,1,FALSE)[0];
        for(int col=0; col<(w/256)*32; ++col)
            ac.insert(ac.end(),co[col]+1,co[col]+64);
    }
    jpeg_finish_decompress(&dc);
    jpeg_destroy_decompress(&dc);
    std::free(buf);
    return ac;
}

int main(int argc, char **argv) {
    if(argc!=5) return 1;
    int w=std::atoi(argv[1]), h=std::atoi(argv[2]), q=std::atoi(argv[3]);
    float mu=std::strtof(argv[4],nullptr);
    if(w<256 || h<256 || q<1 || q>100 || mu<0 || mu>0.90f) return 2;
    Pixels base(w*h*3),sr(base.size());
    for(auto p:{&base,&sr}) if(std::fread(p->data(),1,p->size(),stdin)!=p->size()) return 3;
    unsigned long n0,n1;
    auto a=encode(base,sr,w,h,q,mu,n0),b=encode(base,sr,w,h,q,mu+0.10f,n1);
    int nx=w/256, ny=h/256;
    std::vector<int> delta(nx*ny);
    for(size_t k=0;k<a.size();++k) {
        size_t blk=k/63, col=blk%(nx*32), row=blk/(nx*32);
        delta[(row/32)*nx+col/32] += (a[k]!=b[k]);
    }
    std::printf("%lu %lu",n0,n1);
    for(int count:delta) std::printf(" %d",count);
    std::puts("");
}
