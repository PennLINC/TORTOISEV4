#ifndef _ESTIMATEMAPMRISUB_H
#define _ESTIMATEMAPMRISUB_H

#include "TORTOISE.h"
#include "../utilities/read_3Dvolume_from_4D.h"
#include "bmat2q.h"
#include "fit_mapmri.h"
#include "../utilities/math_utilities.h"

inline MAPType PadMAPCoeffsSub(const MAPType &coeffs, int ncoeffs_out)
{
    MAPType out;
    out.SetSize(ncoeffs_out);
    out.Fill(0);

    unsigned int lim = std::min((unsigned int)ncoeffs_out,(unsigned int)coeffs.Size());
    for(unsigned int i=0;i<lim;i++)
        out[i]=coeffs[i];

    return out;
}




MAPImageType::Pointer EstimateMAPMRI_sub_nomm(int MAP_DEGREE,std::vector<ImageType3D::Pointer> dwis,vnl_matrix<double> Bmatrix, ImageType3D::Pointer A0_image,EVecImageType::Pointer evec_image, EValImageType::Pointer eval_image, std::vector<int> & DT_indices, double small_delta,double big_delta, ImageType3D::Pointer mask_image,std::vector<ImageType3DBool::Pointer> inclusion_img)
{
    auto stream= TORTOISE::stream;        //for logging

    int N_MAPMRI_COEFFS =((((MAP_DEGREE/2)+1)*((MAP_DEGREE/2)+2)*(4*(MAP_DEGREE/2)+3))/6);

    int Nvols=Bmatrix.rows();

    MAPImageType::Pointer mapmri_image =  MAPImageType::New();
    mapmri_image->SetRegions(eval_image->GetLargestPossibleRegion());
    mapmri_image->SetNumberOfComponentsPerPixel(N_MAPMRI_COEFFS) ;
    mapmri_image->Allocate();
    mapmri_image->SetOrigin(eval_image->GetOrigin());
    mapmri_image->SetDirection(eval_image->GetDirection());
    mapmri_image->SetSpacing(eval_image->GetSpacing());
    MAPType zero;     zero.SetSize(N_MAPMRI_COEFFS);     zero.Fill(0);
    mapmri_image->FillBuffer(zero);

    EValImageType::SizeType size = eval_image->GetLargestPossibleRegion().GetSize();

    std::vector<int> all_indices;
    if(DT_indices.size()>0)
        all_indices= DT_indices;
    else
    {
        for(int ma=0;ma<Nvols;ma++)
            all_indices.push_back(ma);
    }

    (*stream)<<"Computing MAPMRI with degree: "<<MAP_DEGREE<<std::endl;

    #pragma omp parallel for
    for(int k=0;k<size[2];k++)
    {
        TORTOISE::EnableOMPThread();

        ImageType3D::IndexType index3;
        index3[2]=k;
        for(int j=0;j<size[1];j++)
        {
            index3[1]=j;
            for(int i=0;i<size[0];i++)
            {
                index3[0]=i;

                if(A0_image->GetPixel(index3)<=0)
                    continue;

                if(mask_image && mask_image->GetPixel(index3)==0)
                    continue;

                EValType eval = eval_image->GetPixel(index3);
                if(!isfinite(eval[0]) || !isfinite(eval[1]) || !isfinite(eval[2]))
                    continue;
                if(eval[0]<=MAPMRI_EIGEN_EPS || eval[1]<=MAPMRI_EIGEN_EPS || eval[2]<=MAPMRI_EIGEN_EPS)
                    continue;

                std::vector<int> curr_all_indices= all_indices;
                if(inclusion_img.size())
                {
                    curr_all_indices.resize(0);
                    for(int vol=0;vol<all_indices.size();vol++)
                    {
                        int vol_id= all_indices[vol];
                        float inc= inclusion_img[vol_id]->GetPixel(index3);
                        if(inc!=0)
                            curr_all_indices.push_back(all_indices[vol]);
                    }
                }

                if(curr_all_indices.size()<2)
                    continue;

                vnl_matrix<double> curr_qq_orig= bmat2q(Bmatrix,curr_all_indices,small_delta,big_delta);
                if(!MAPMRIMatrixIsFinite(curr_qq_orig))
                    continue;

                std::vector<int> valid_indices;
                valid_indices.reserve(curr_all_indices.size());
                for(int vol=0;vol<curr_all_indices.size();vol++)
                {
                    int vol_id= curr_all_indices[vol];
                    double nval = dwis[vol_id]->GetPixel(index3);
                    if(nval <=0 || !isfinite(nval))
                    {
                        std::vector<float> data_for_median;

                        ImageType3D::IndexType newind;
                        newind[2]=k;
                        for(int i2= std::max(i-1,0);i2<=std::min(i+1,(int)size[0]-1);i2++)
                        {
                            newind[0]=i2;
                            for(int j2= std::max(j-1,0);j2<=std::min(j+1,(int)size[1]-1);j2++)
                            {
                                newind[1]=j2;

                                float newval= dwis[vol_id]->GetPixel(newind);
                                if(newval >0 && isfinite(newval))
                                    data_for_median.push_back(newval);
                            }
                        }

                        if(data_for_median.size())
                            nval=median(data_for_median);
                    }

                    if(nval >0 && isfinite(nval))
                        valid_indices.push_back(vol);
                }

                if(valid_indices.size()<2)
                    continue;

                std::vector<float> curr_signal(valid_indices.size(),0);
                vnl_matrix<double> curr_qq(3,valid_indices.size());
                for(int vol=0;vol<valid_indices.size();vol++)
                {
                    int curr_vol= valid_indices[vol];
                    int vol_id= curr_all_indices[curr_vol];
                    curr_signal[vol]= dwis[vol_id]->GetPixel(index3);
                    if(curr_signal[vol] <=0 || !isfinite(curr_signal[vol]))
                    {
                        std::vector<float> data_for_median;

                        ImageType3D::IndexType newind;
                        newind[2]=k;
                        for(int i2= std::max(i-1,0);i2<=std::min(i+1,(int)size[0]-1);i2++)
                        {
                            newind[0]=i2;
                            for(int j2= std::max(j-1,0);j2<=std::min(j+1,(int)size[1]-1);j2++)
                            {
                                newind[1]=j2;
                                float newval= dwis[vol_id]->GetPixel(newind);
                                if(newval >0 && isfinite(newval))
                                    data_for_median.push_back(newval);
                            }
                        }
                        if(data_for_median.size())
                            curr_signal[vol]=median(data_for_median);
                    }

                    curr_qq(0,vol)= curr_qq_orig(0,curr_vol);
                    curr_qq(1,vol)= curr_qq_orig(1,curr_vol);
                    curr_qq(2,vol)= curr_qq_orig(2,curr_vol);
                }

                EVecType R = evec_image->GetPixel(index3);
                vnl_matrix<double> qqtmp= R * curr_qq;
                if(!MAPMRIMatrixIsFinite(qqtmp))
                    continue;

                for(int fit_order=MAP_DEGREE;fit_order>=2;fit_order-=2)
                {
                    if(curr_signal.size() < (GetMAPMRICoeffsForOrder(fit_order)+2))
                        continue;

                    MAPType coeffs= FitMAPMRI(curr_signal, A0_image->GetPixel(index3), fit_order, eval, qqtmp,big_delta-small_delta/3. ,0);
                    if(!MAPMRICoeffsAreValid(coeffs))
                        coeffs= FitMAPMRI(curr_signal, A0_image->GetPixel(index3), fit_order, eval, qqtmp,big_delta-small_delta/3. ,1E-6);
                    if(!MAPMRICoeffsAreValid(coeffs))
                        coeffs= FitMAPMRI(curr_signal, A0_image->GetPixel(index3), fit_order, eval, qqtmp,big_delta-small_delta/3. ,1E-4);

                    if(MAPMRICoeffsAreValid(coeffs))
                    {
                        mapmri_image->SetPixel(index3,PadMAPCoeffsSub(coeffs,N_MAPMRI_COEFFS));
                        break;
                    }
                }
             }
         }
         TORTOISE::DisableOMPThread();
     }


    return mapmri_image;


}




#endif
